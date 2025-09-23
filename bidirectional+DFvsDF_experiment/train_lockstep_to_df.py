import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import os
import argparse
import matplotlib.pyplot as plt
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset import SequenceDataset, UniformSineGenerator
from bidirectional_transformer import BidirectionalTransformer

def train_lockstep(
    model: BidirectionalTransformer,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    num_epochs: int = 300
) -> list:
    """Train the model using lockstep noise (same noise level for all frames)."""
    losses = []
    model.train()
    
    for epoch in range(num_epochs):
        epoch_losses = []
        
        for batch in tqdm(train_loader, desc=f"Lockstep Epoch {epoch+1}/{num_epochs}"):
            x = batch.to(device)
            batch_size = x.shape[0]
            
            # Sample random noise
            noise = torch.randn_like(x)
            
            # Sample single time for all frames
            t = torch.rand(batch_size, device=device)
            t = t.view(batch_size, 1).expand(-1, x.shape[1])  # Expand to all frames
            
            # Linear interpolation
            t_expanded = t.unsqueeze(-1)
            x_t = noise + (x - noise) * t_expanded
            
            # Target velocities
            target_velocities = x - noise
            
            # Get model predictions
            pred_velocities = model(x_t, t)
            
            # Compute loss
            loss = torch.mean((pred_velocities - target_velocities) ** 2)
            
            # Optimization step
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_losses.append(loss.item())
        
        avg_loss = np.mean(epoch_losses)
        losses.append(avg_loss)
        print(f"Lockstep Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.6f}")
    
    return losses

def train_diffusion_forcing(
    model: BidirectionalTransformer,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    num_epochs: int = 300
) -> list:
    """Train the model using diffusion forcing (independent noise levels per frame)."""
    losses = []
    model.train()
    
    for epoch in range(num_epochs):
        epoch_losses = []
        
        for batch in tqdm(train_loader, desc=f"DF Epoch {epoch+1}/{num_epochs}"):
            x = batch.to(device)
            batch_size = x.shape[0]
            
            # Sample random noise
            noise = torch.randn_like(x)
            
            # Sample independent times for each frame
            num_frames = x.shape[1]
            t = torch.rand(batch_size, num_frames, device=device)
            
            # Linear interpolation
            t_expanded = t.unsqueeze(-1)
            x_t = noise + (x - noise) * t_expanded
            
            # Target velocities
            target_velocities = x - noise
            
            # Get model predictions
            pred_velocities = model(x_t, t)
            
            # Compute loss
            loss = torch.mean((pred_velocities - target_velocities) ** 2)
            
            # Optimization step
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_losses.append(loss.item())
        
        avg_loss = np.mean(epoch_losses)
        losses.append(avg_loss)
        print(f"DF Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.6f}")
    
    return losses

def plot_losses(lockstep_losses, df_losses, save_path):
    """Plot and save both training phases' losses."""
    plt.figure(figsize=(12, 6))
    
    # Plot lockstep training losses
    plt.subplot(1, 2, 1)
    plt.plot(lockstep_losses, label='Training Loss')
    plt.title('Lockstep Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()
    
    # Plot diffusion forcing training losses
    plt.subplot(1, 2, 2)
    plt.plot(df_losses, label='Training Loss')
    plt.title('Diffusion Forcing Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def main(args):
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create dataset
    data_generator = UniformSineGenerator(sequence_length=args.sequence_length, amplitude=args.amplitude)
    dataset = SequenceDataset(data_generator, size=args.dataset_size)
    train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    
    # Create model
    model = BidirectionalTransformer(
        frame_dim=2,
        sequence_length=args.sequence_length,
        hidden_dim=args.hidden_dim,
        time_embed_dim=args.time_embed_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout
    ).to(device)
    
    # Phase 1: Lockstep Training
    print("\nPhase 1: Lockstep Training")
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    lockstep_losses = train_lockstep(model, train_loader, optimizer, device, num_epochs=args.lockstep_epochs)
    
    # Save intermediate model
    intermediate_path = os.path.join(
        "models/bidirectional_to_diffusionforcing",
        f"lockstep_pretrained_seq{args.sequence_length}_h{args.hidden_dim}_l{args.num_layers}_heads{args.num_heads}.pt"
    )
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'losses': lockstep_losses,
        'args': args
    }, intermediate_path)
    
    # Phase 2: Diffusion Forcing Training
    print("\nPhase 2: Diffusion Forcing Training")
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)  # Fresh optimizer
    df_losses = train_diffusion_forcing(model, train_loader, optimizer, device, num_epochs=args.df_epochs)
    
    # Save final model
    final_path = os.path.join(
        "models/bidirectional_to_diffusionforcing",
        f"final_df_seq{args.sequence_length}_h{args.hidden_dim}_l{args.num_layers}_heads{args.num_heads}.pt"
    )
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'lockstep_losses': lockstep_losses,
        'df_losses': df_losses,
        'args': args
    }, final_path)
    
    # Plot and save losses
    plot_losses(
        lockstep_losses,
        df_losses,
        os.path.join(
            "bidirectional+DFvsDF_experiment",
            f"training_losses_seq{args.sequence_length}_h{args.hidden_dim}_l{args.num_layers}_heads{args.num_heads}.png"
        )
    )
    
    print("\nTraining completed!")
    print(f"Intermediate model (after lockstep) saved as: {intermediate_path}")
    print(f"Final model (after DF) saved as: {final_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Bidirectional Transformer with Lockstep then Diffusion Forcing')
    
    # Model parameters
    parser.add_argument('--hidden_dim', type=int, default=128, help='Hidden dimension of the transformer')
    parser.add_argument('--time_embed_dim', type=int, default=128, help='Time embedding dimension')
    parser.add_argument('--num_layers', type=int, default=3, help='Number of transformer layers')
    parser.add_argument('--num_heads', type=int, default=4, help='Number of attention heads')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    
    # Training parameters
    parser.add_argument('--batch_size', type=int, default=128, help='Training batch size')
    parser.add_argument('--learning_rate', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--lockstep_epochs', type=int, default=300, help='Number of lockstep training epochs')
    parser.add_argument('--df_epochs', type=int, default=300, help='Number of diffusion forcing training epochs')
    
    # Dataset parameters
    parser.add_argument('--sequence_length', type=int, default=5, help='Length of sequences')
    parser.add_argument('--amplitude', type=float, default=1.0, help='Amplitude of sine waves')
    parser.add_argument('--dataset_size', type=int, default=1000, help='Number of training sequences')
    
    args = parser.parse_args()
    main(args)
