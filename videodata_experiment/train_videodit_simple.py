#!/usr/bin/env python3
"""
Simplified VideoDiT training with Flow Matching.
- Continuous time t ∈ [0,1] (no discrete timesteps)
- Velocity prediction: v = x_0 - noise
- Fixed class conditioning (class_idx=0)
- Clean, minimal implementation
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
import json

from models import VideoDiT
from tokenized_dataset import TokenizedVideoDataset, collate_fn_uniform


def train():
    # ========================================================================
    # Configuration
    # ========================================================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")
    
    # Simple hyperparameters
    num_videos = 1
    num_epochs = 4000
    batch_size = 10
    learning_rate = 1e-4
    num_frames = 8
    
    # Model config
    model_config = {
        'input_size': 8,
        'patch_size': 2,
        'in_channels': 4,
        'hidden_size': 256,
        'depth': 6,
        'num_heads': 8,
        'num_classes': 101,
        'learn_sigma': False
    }
    
    save_dir = Path("videodit_simple_results")
    save_dir.mkdir(exist_ok=True)
    
    # ========================================================================
    # Load Dataset
    # ========================================================================
    print("Loading dataset...")
    dataset = TokenizedVideoDataset(
        tokenized_dir="UCF101_simple_tokenized",
        max_frames=num_frames
    )
    
    # Take first num_videos for overfitting
    train_dataset = Subset(dataset, list(range(num_videos)))
    
    def collate_fn(batch):
        """Convert (T,C,H,W) to (C,T,H,W) for VideoDiT."""
        batch_dict = collate_fn_uniform(batch)
        latents = batch_dict['latents'].permute(0, 2, 1, 3, 4)  # (B,T,C,H,W) → (B,C,T,H,W)
        return latents
    
    dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )
    
    sample_batch = next(iter(dataloader))
    print(f"Dataset: {len(train_dataset)} videos")
    print(f"Batch shape: {sample_batch.shape}\n")  # (B, C, T, H, W)
    
    # ========================================================================
    # Create Model
    # ========================================================================
    print("Creating VideoDiT model...")
    model = VideoDiT(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {num_params:,}\n")
    
    # ========================================================================
    # Training Loop - Flow Matching
    # ========================================================================
    print(f"Training for {num_epochs} epochs with Flow Matching...")
    print("=" * 70)
    
    loss_history = []
    
    for epoch in tqdm(range(num_epochs), desc="Training"):
        model.train()
        epoch_loss = 0.0
        
        for x_0 in dataloader:
            x_0 = x_0.to(device)  # (B, C, T, H, W) - target data
            batch_size = x_0.shape[0]
            
            # Sample random timesteps t ~ Uniform(0, 1)
            t = torch.rand(batch_size, device=device)
            
            # Sample noise
            noise = torch.randn_like(x_0)
            
            # Flow matching interpolation: x_t = (1-t) * noise + t * x_0
            t_expanded = t.view(batch_size, 1, 1, 1, 1)
            x_t = (1 - t_expanded) * noise + t_expanded * x_0
            
            # Target velocity: v = x_0 - noise
            v_target = x_0 - noise
            
            # Predict velocity (class_idx fixed to 0)
            class_idx = torch.zeros(batch_size, dtype=torch.long, device=device)
            
            # Convert t to same range as DDPM timesteps for model compatibility
            # Model expects timesteps, so we scale t ∈ [0,1] to [0,999]
            t_scaled = (t * 999).long()
            
            v_pred = model(x_t, t_scaled, class_idx)
            
            # MSE loss
            loss = F.mse_loss(v_pred, v_target)
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(dataloader)
        loss_history.append(avg_loss)
        
        if (epoch + 1) % 200 == 0 or epoch == 0:
            tqdm.write(f"Epoch [{epoch+1:4d}/{num_epochs}] Loss: {avg_loss:.6f}")
    
    print("=" * 70)
    print("Training complete!\n")
    
    # ========================================================================
    # Save Results
    # ========================================================================
    print("Saving results...")
    
    # Loss plot
    plt.figure(figsize=(10, 6))
    plt.plot(loss_history, linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('MSE Loss', fontsize=12)
    plt.title('VideoDiT Flow Matching Training', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig(save_dir / "loss_curve.png", dpi=150)
    print(f"✓ Saved: {save_dir / 'loss_curve.png'}")
    
    # Loss data
    with open(save_dir / "loss_history.json", 'w') as f:
        json.dump({'loss_history': loss_history}, f, indent=2)
    
    # Model checkpoint
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_config': model_config,
        'loss_history': loss_history,
        'num_videos': num_videos,
        'num_epochs': num_epochs,
    }, save_dir / "videodit_flowmatching.pt")
    print(f"✓ Saved: {save_dir / 'videodit_flowmatching.pt'}")
    
    # ========================================================================
    # Generate Samples - Euler Method
    # ========================================================================
    print("\n" + "=" * 70)
    print("Generating samples with Euler ODE solver...")
    print("=" * 70)
    
    model.eval()
    
    @torch.no_grad()
    def sample_euler(model, shape, num_steps=100, device='cuda'):
        """
        Sample using Euler method for flow matching ODE.
        dx/dt = v(x_t, t)
        """
        # Start from noise (t=0)
        x = torch.randn(shape, device=device)
        
        # Fixed class_idx = 0
        class_idx = torch.zeros(shape[0], dtype=torch.long, device=device)
        
        dt = 1.0 / num_steps
        
        for i in tqdm(range(num_steps), desc="Sampling"):
            t = i / num_steps
            t_batch = torch.full((shape[0],), t * 999, device=device, dtype=torch.long)
            
            # Predict velocity
            v = model(x, t_batch, class_idx)
            
            # Euler step: x_{t+dt} = x_t + v * dt
            x = x + v * dt
        
        return x
    
    # Generate samples
    num_samples = 5
    sample_shape = (num_samples, 4, num_frames, 8, 8)
    
    print(f"\nGenerating {num_samples} samples...")
    samples = sample_euler(model, sample_shape, num_steps=100, device=device)
    
    # Save samples
    torch.save({
        'samples': samples.cpu(),
        'class_idx': torch.zeros(num_samples),
    }, save_dir / "generated_samples.pt")
    print(f"✓ Saved: {save_dir / 'generated_samples.pt'}")
    
    # Visualize latent samples
    samples_np = samples.cpu().numpy()
    
    fig, axes = plt.subplots(num_samples, num_frames, figsize=(num_frames * 2, num_samples * 2))
    for i in range(num_samples):
        for t in range(num_frames):
            ax = axes[i, t] if num_samples > 1 else axes[t]
            frame = samples_np[i, 0, t, :, :]
            frame_norm = (frame - frame.min()) / (frame.max() - frame.min() + 1e-8)
            ax.imshow(frame_norm, cmap='viridis')
            ax.axis('off')
    
    plt.suptitle('Generated Samples (Latent Space)', fontsize=14, y=0.98)
    plt.tight_layout()
    plt.savefig(save_dir / "generated_samples.png", dpi=150)
    print(f"✓ Saved: {save_dir / 'generated_samples.png'}")
    
    # ========================================================================
    # Summary
    # ========================================================================
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print("=" * 70)
    print(f"\nResults in: {save_dir}")
    print(f"Final loss: {loss_history[-1]:.6f}")
    print(f"Initial loss: {loss_history[0]:.6f}")
    print(f"Reduction: {(1 - loss_history[-1]/loss_history[0])*100:.1f}%")
    print("\nFlow Matching Benefits:")
    print("  ✓ Simpler: No noise schedules, just t ∈ [0,1]")
    print("  ✓ Faster: Straight-path interpolation")
    print("  ✓ Cleaner: Velocity prediction is more direct")
    print("\nNext: Run decode_generated_samples.py to convert to RGB")
    print("=" * 70)


if __name__ == "__main__":
    train()

