#!/usr/bin/env python3
"""
Simple training script to overfit VideoDiT on videos using Flow Matching.
Clean and minimal - just t and 1-t!
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
import json
from diffusers import AutoencoderKL

from models import VideoDiT
from tokenized_dataset import TokenizedVideoDataset, collate_fn_uniform


def train():
    # ========================================================================
    # Configuration
    # ========================================================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Training hyperparameters
    num_videos = 2           # Overfit on 2 videos
    num_epochs = 4000        # Many epochs to overfit
    batch_size = 2           # Match num_videos for consistent batches
    learning_rate = 1e-4
    num_frames = 8           # Use 8 frames per video
    
    # Model hyperparameters
    model_config = {
        'input_size': 8,     # Latent spatial size
        'patch_size': 2,     # 2x2 patches -> 4x4 = 16 patches per frame
        'in_channels': 4,    # VAE latent channels
        'hidden_size': 256,  # Small transformer
        'depth': 6,          # 6 layers
        'num_heads': 8,      # 8 attention heads
        'num_classes': 101,  # UCF-101 classes
        'learn_sigma': False # Just predict noise (simpler)
    }
    
    save_dir = Path("videodit_overfit_results")
    save_dir.mkdir(exist_ok=True)
    
    # ========================================================================
    # Load Dataset
    # ========================================================================
    print("\nLoading dataset...")
    dataset = TokenizedVideoDataset(
        tokenized_dir="UCF101_simple_tokenized",
        max_frames=num_frames  # Limit to 8 frames
    )
    
    # Take only first 10 videos for overfitting
    subset_indices = list(range(num_videos))
    train_dataset = Subset(dataset, subset_indices)
    
    # Custom collate function to handle shape conversion
    def collate_fn_videodit(batch):
        """Collate function that converts (T,C,H,W) to (C,T,H,W) for VideoDiT."""
        # Use uniform collation to get same length
        batch_dict = collate_fn_uniform(batch)
        latents = batch_dict['latents']  # (B, T, C, H, W)
        
        # Convert to (B, C, T, H, W) for VideoDiT
        latents = latents.permute(0, 2, 1, 3, 4)
        
        return {
            'latents': latents,
            'class_idx': batch_dict['class_idx'],
            'class_names': batch_dict['class_names'],
            'video_names': batch_dict['video_names']
        }
    
    dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn_videodit,
        num_workers=0
    )
    
    # Print dataset info
    print(f"Dataset: {len(train_dataset)} videos")
    sample_batch = next(iter(dataloader))
    print(f"Batch latents shape: {sample_batch['latents'].shape}")  # (B, C, T, H, W)
    print(f"Class indices: {sample_batch['class_idx']}")
    print(f"Videos: {sample_batch['video_names']}")
    
    # ========================================================================
    # Visualize Training Videos (First Frame)
    # ========================================================================
    print("\nLoading VAE to visualize training videos...")
    vae = AutoencoderKL.from_pretrained(
        "stabilityai/sd-vae-ft-mse",
        torch_dtype=torch.float32
    )
    vae.eval().to(device)
    
    print("Showing first frame of each training video...")
    
    # Get all training videos
    all_train_latents = []
    all_train_names = []
    all_train_classes = []
    
    for batch in dataloader:
        all_train_latents.append(batch['latents'])
        all_train_names.extend(batch['video_names'])
        all_train_classes.extend(batch['class_names'])
    
    all_train_latents = torch.cat(all_train_latents, dim=0)[:num_videos]
    
    # Decode first frame of each video
    first_frames_latent = all_train_latents[:, :, 0, :, :]  # (N, C, H, W)
    
    with torch.no_grad():
        first_frames_rgb = vae.decode(first_frames_latent.to(device)).sample
        first_frames_rgb = (first_frames_rgb + 1.0) / 2.0
        first_frames_rgb = torch.clamp(first_frames_rgb, 0.0, 1.0).cpu()
    
    # Visualize first frames
    fig, axes = plt.subplots(1, num_videos, figsize=(num_videos * 4, 4))
    if num_videos == 1:
        axes = [axes]
    
    for i in range(num_videos):
        frame_rgb = first_frames_rgb[i].permute(1, 2, 0).numpy()  # (H, W, 3)
        axes[i].imshow(frame_rgb)
        axes[i].axis('off')
        axes[i].set_title(f"{all_train_names[i][:20]}\n{all_train_classes[i]}", fontsize=10)
    
    plt.suptitle('Training Videos - First Frame (RGB)', fontsize=14)
    plt.tight_layout()
    
    preview_path = save_dir / "training_videos_preview.png"
    plt.savefig(preview_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved training video preview to: {preview_path}")
    plt.close()
    
    # ========================================================================
    # Create Model
    # ========================================================================
    print("\nCreating VideoDiT model...")
    model = VideoDiT(**model_config).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")
    print(f"Model config: {model_config}")
    
    # ========================================================================
    # Setup Optimizer
    # ========================================================================
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    
    # ========================================================================
    # Training Loop - Flow Matching
    # ========================================================================
    print(f"\nTraining for {num_epochs} epochs with Flow Matching...")
    print("=" * 70)
    
    loss_history = []
    
    for epoch in tqdm(range(num_epochs), desc="Training"):
        model.train()
        epoch_loss = 0.0
        num_batches = 0
        
        for batch in dataloader:
            # Get batch
            x_0 = batch['latents'].to(device)  # (B, C, T, H, W) - clean data
            batch_size = x_0.shape[0]
            
            # Fixed class_idx = 0 (no class variation)
            class_idx = torch.zeros(batch_size, dtype=torch.long, device=device)
            
            # Sample t ~ Uniform(0, 1)
            t = torch.rand(batch_size, device=device)
            
            # Sample noise
            noise = torch.randn_like(x_0)
            
            # Flow matching: x_t = (1-t) * noise + t * x_0
            t_expanded = t.view(batch_size, 1, 1, 1, 1)
            x_t = (1 - t_expanded) * noise + t_expanded * x_0
            
            # Target velocity: v = x_0 - noise
            v_target = x_0 - noise
            
            # Predict velocity with continuous t ∈ [0, 1]
            v_pred = model(x_t, t, class_idx)
            
            # MSE loss
            loss = F.mse_loss(v_pred, v_target)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
        
        # Average loss for epoch
        avg_loss = epoch_loss / num_batches
        loss_history.append(avg_loss)
        
        # Print progress
        if (epoch + 1) % 200 == 0 or epoch == 0:
            tqdm.write(f"Epoch [{epoch+1:4d}/{num_epochs}] Loss: {avg_loss:.6f}")
    
    print("=" * 70)
    print("Training complete!")
    
    # ========================================================================
    # Save Loss Plot
    # ========================================================================
    print("\nSaving loss plot...")
    plt.figure(figsize=(10, 6))
    plt.plot(loss_history, linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('MSE Loss', fontsize=12)
    plt.title('VideoDiT Training Loss (Overfitting on 10 Videos)', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')  # Log scale to see convergence better
    plt.tight_layout()
    
    loss_plot_path = save_dir / "loss_curve.png"
    plt.savefig(loss_plot_path, dpi=150)
    print(f"Saved loss plot to: {loss_plot_path}")
    
    # Save loss data
    loss_data_path = save_dir / "loss_history.json"
    with open(loss_data_path, 'w') as f:
        json.dump({'loss_history': loss_history}, f, indent=2)
    print(f"Saved loss data to: {loss_data_path}")
    
    # ========================================================================
    # Save Model
    # ========================================================================
    model_path = save_dir / "videodit_overfitted.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_config': model_config,
        'loss_history': loss_history,
        'num_videos': num_videos,
        'num_epochs': num_epochs,
    }, model_path)
    print(f"Saved model to: {model_path}")
    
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
        Simple Euler ODE solver for flow matching.
        Just t and 1-t - super clean!
        """
        # Start from noise (t=0)
        x = torch.randn(shape, device=device)
        
        # Fixed class_idx = 0
        class_idx = torch.zeros(shape[0], dtype=torch.long, device=device)
        
        # Time step
        dt = 1.0 / num_steps
        
        for i in tqdm(range(num_steps), desc="Sampling"):
            t = i / num_steps  # Continuous t ∈ [0, 1]
            t_batch = torch.full((shape[0],), t, device=device)
            
            # Predict velocity
            v = model(x, t_batch, class_idx)
            
            # Euler step: x_{t+dt} = x_t + v * dt
            x = x + v * dt
        
        return x
    
    # Generate samples
    num_samples = 5
    
    print(f"\nGenerating {num_samples} samples...")
    
    # Sample shape: (num_samples, C, T, H, W)
    sample_shape = (num_samples, model_config['in_channels'], num_frames, 
                   model_config['input_size'], model_config['input_size'])
    
    samples = sample_euler(model, sample_shape, num_steps=100, device=device)
    
    # ========================================================================
    # Decode Samples to RGB with VAE
    # ========================================================================
    print("\nDecoding samples to RGB...")
    
    # Load VAE
    print("Loading Stable Diffusion VAE...")
    vae = AutoencoderKL.from_pretrained(
        "stabilityai/sd-vae-ft-mse",
        torch_dtype=torch.float32
    )
    vae.eval().to(device)
    print("✓ VAE loaded")
    
    def decode_video_latents(latents, vae, device='cuda'):
        """Decode video latents frame-by-frame."""
        N, C, T, H, W = latents.shape
        latents = latents.to(device)
        
        all_frames = []
        with torch.no_grad():
            for t in tqdm(range(T), desc="Decoding frames", leave=False):
                frame_latents = latents[:, :, t, :, :]  # (N, C, H, W)
                decoded = vae.decode(frame_latents).sample  # (N, 3, H_out, W_out)
                decoded = (decoded + 1.0) / 2.0  # [-1, 1] -> [0, 1]
                decoded = torch.clamp(decoded, 0.0, 1.0)
                all_frames.append(decoded.cpu())
        
        # Stack: (N, T, 3, H_out, W_out)
        return torch.stack(all_frames, dim=1)
    
    # Decode generated samples
    samples_rgb = decode_video_latents(samples, vae, device)
    print(f"✓ Decoded samples shape: {samples_rgb.shape}")
    
    # Decode training data for comparison
    train_batch = next(iter(dataloader))
    train_latents = train_batch['latents'][:num_samples]
    train_rgb = decode_video_latents(train_latents, vae, device)
    print(f"✓ Decoded training data shape: {train_rgb.shape}")
    
    # ========================================================================
    # Visualize Decoded RGB Samples
    # ========================================================================
    print("\nVisualizing decoded RGB samples...")
    
    # Convert to numpy for plotting
    samples_rgb_np = samples_rgb.numpy()  # (N, T, 3, H, W)
    
    # Create grid of RGB frames
    fig, axes = plt.subplots(num_samples, num_frames, figsize=(num_frames * 2, num_samples * 2))
    
    for i in range(num_samples):
        for t in range(num_frames):
            ax = axes[i, t] if num_samples > 1 else axes[t]
            
            # Get RGB frame (3, H, W) -> (H, W, 3)
            frame_rgb = samples_rgb_np[i, t].transpose(1, 2, 0)
            
            ax.imshow(frame_rgb)
            ax.axis('off')
            
            if t == 0:
                ax.set_title(f"Generated {i+1}", fontsize=8)
    
    plt.suptitle('Generated Video Samples (RGB)', fontsize=14, y=0.98)
    plt.tight_layout()
    
    samples_rgb_path = save_dir / "generated_samples_rgb.png"
    plt.savefig(samples_rgb_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved RGB samples to: {samples_rgb_path}")
    
    # ========================================================================
    # Visualize Training Data RGB
    # ========================================================================
    print("\nVisualizing training data RGB...")
    
    train_rgb_np = train_rgb.numpy()  # (N, T, 3, H, W)
    
    fig, axes = plt.subplots(num_samples, num_frames, figsize=(num_frames * 2, num_samples * 2))
    
    for i in range(min(num_samples, train_rgb_np.shape[0])):
        for t in range(num_frames):
            ax = axes[i, t] if num_samples > 1 else axes[t]
            
            # Get RGB frame
            frame_rgb = train_rgb_np[i, t].transpose(1, 2, 0)
            
            ax.imshow(frame_rgb)
            ax.axis('off')
            
            if t == 0:
                ax.set_title(f"Training {i+1}", fontsize=8)
    
    plt.suptitle('Training Data (RGB)', fontsize=14, y=0.98)
    plt.tight_layout()
    
    train_rgb_path = save_dir / "training_data_rgb.png"
    plt.savefig(train_rgb_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved training RGB to: {train_rgb_path}")
    
    # ========================================================================
    # Side-by-Side Comparison
    # ========================================================================
    print("\nCreating side-by-side comparison...")
    
    fig, axes = plt.subplots(2, num_frames, figsize=(num_frames * 2, 4))
    
    # Show first generated sample
    for t in range(num_frames):
        # Generated (top row)
        ax_gen = axes[0, t]
        frame_gen = samples_rgb_np[0, t].transpose(1, 2, 0)
        ax_gen.imshow(frame_gen)
        ax_gen.axis('off')
        if t == 0:
            ax_gen.set_ylabel('Generated', fontsize=10)
        
        # Training (bottom row)
        ax_train = axes[1, t]
        frame_train = train_rgb_np[0, t].transpose(1, 2, 0)
        ax_train.imshow(frame_train)
        ax_train.axis('off')
        if t == 0:
            ax_train.set_ylabel('Training', fontsize=10)
    
    plt.suptitle('Comparison: Generated vs Training (RGB)', fontsize=14)
    plt.tight_layout()
    
    comparison_path = save_dir / "comparison_rgb.png"
    plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved comparison to: {comparison_path}")
    
    # ========================================================================
    # Visualize Latent Samples (keep for debugging)
    # ========================================================================
    print("\nVisualizing latent samples...")
    
    # Convert samples to numpy for visualization
    samples_np = samples.cpu().numpy()
    
    # Create grid of frames from each sample
    fig, axes = plt.subplots(num_samples, num_frames, figsize=(num_frames * 2, num_samples * 2))
    
    for i in range(num_samples):
        for t in range(num_frames):
            ax = axes[i, t] if num_samples > 1 else axes[t]
            
            # Get frame (C, H, W) and take first channel for visualization
            frame = samples_np[i, 0, t, :, :]  # First channel
            
            # Normalize to [0, 1] for display
            frame_normalized = (frame - frame.min()) / (frame.max() - frame.min() + 1e-8)
            
            ax.imshow(frame_normalized, cmap='viridis')
            ax.axis('off')
            
            if t == 0:
                ax.set_title(f"Sample {i+1}", fontsize=8)
    
    plt.suptitle('Generated Video Samples (Latent Space)', fontsize=14, y=0.98)
    plt.tight_layout()
    
    samples_plot_path = save_dir / "generated_samples.png"
    plt.savefig(samples_plot_path, dpi=150, bbox_inches='tight')
    print(f"Saved samples visualization to: {samples_plot_path}")
    
    # Also save raw sample latents
    samples_path = save_dir / "generated_samples.pt"
    torch.save({
        'samples': samples.cpu(),
        'class_idx': torch.zeros(num_samples),
    }, samples_path)
    print(f"Saved raw samples to: {samples_path}")
    
    # ========================================================================
    # Visualize Latent Training Data (for debugging)
    # ========================================================================
    print("\nVisualizing training latents...")
    
    train_latents_np = train_latents.cpu().numpy()
    
    fig, axes = plt.subplots(num_samples, num_frames, figsize=(num_frames * 2, num_samples * 2))
    
    for i in range(min(num_samples, train_latents_np.shape[0])):
        for t in range(num_frames):
            ax = axes[i, t] if num_samples > 1 else axes[t]
            
            # Get frame (C, H, W) and take first channel
            frame = train_latents_np[i, 0, t, :, :]
            
            # Normalize to [0, 1]
            frame_normalized = (frame - frame.min()) / (frame.max() - frame.min() + 1e-8)
            
            ax.imshow(frame_normalized, cmap='viridis')
            ax.axis('off')
            
            if t == 0:
                ax.set_title(f"Training {i+1}", fontsize=8)
    
    plt.suptitle('Training Data (Latent Space)', fontsize=14, y=0.98)
    plt.tight_layout()
    
    train_plot_path = save_dir / "training_data_latents.png"
    plt.savefig(train_plot_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved training latents to: {train_plot_path}")
    
    # ========================================================================
    # Summary
    # ========================================================================
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print("=" * 70)
    print(f"\nResults saved to: {save_dir}")
    print(f"\nRGB Images (MAIN RESULTS):")
    print(f"  ✓ training_videos_preview.png: First frame of training videos")
    print(f"  ✓ generated_samples_rgb.png  : Generated videos (RGB)")
    print(f"  ✓ training_data_rgb.png      : Training data (RGB)")
    print(f"  ✓ comparison_rgb.png         : Side-by-side comparison")
    print(f"\nTraining Files:")
    print(f"  ✓ loss_curve.png             : Training loss over epochs")
    print(f"  ✓ loss_history.json          : Loss values")
    print(f"  ✓ videodit_overfitted.pt     : Model checkpoint")
    print(f"\nDebug Files (Latent Space):")
    print(f"  ✓ generated_samples.png      : Generated samples (latents)")
    print(f"  ✓ generated_samples.pt       : Raw sample latents")
    print(f"  ✓ training_data_latents.png  : Training data (latents)")
    print(f"\nTraining Results:")
    print(f"  Final loss:     {loss_history[-1]:.6f}")
    print(f"  Initial loss:   {loss_history[0]:.6f}")
    print(f"  Loss reduction: {(1 - loss_history[-1]/loss_history[0])*100:.1f}%")
    print(f"\nFlow Matching:")
    print(f"  ✓ Continuous time t ∈ [0, 1]")
    print(f"  ✓ Velocity prediction: v = x_0 - noise")
    print(f"  ✓ Simple Euler ODE sampling")
    print(f"  ✓ Fixed class_idx = 0")
    print("=" * 70)


if __name__ == "__main__":
    train()

