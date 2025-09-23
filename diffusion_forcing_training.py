import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import os
import argparse
from dataset import SequenceDataset, UniformSineGenerator, ConstantPointGenerator, AlternatingPointsGenerator
from utils import plot_and_save_loss
from bidirectional_transformer import BidirectionalTransformer

def train_diffusion_forcing(
    model: BidirectionalTransformer,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    num_epochs: int = 300
) -> list:
    """Train the flow matching model.
    
    Args:
        model (BidirectionalMLP): The model to train
        train_loader (DataLoader): DataLoader for training data
        optimizer (optim.Optimizer): The optimizer
        device (torch.device): Device to train on
        num_epochs (int): Number of epochs to train for
        
    Returns:
        list: Training losses per epoch
    """
    losses = []
    model.train()
    
    for epoch in range(num_epochs):
        epoch_losses = []
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            # Move batch to device
            x = batch.to(device)  # Shape: (batch_size, num_frames, frame_dim)
            batch_size = x.shape[0]
            
            # Sample random noise
            noise = torch.randn_like(x)  # Shape: (batch_size, num_frames, frame_dim)
            
            # Sample random times for each frame independently
            num_frames = x.shape[1]
            t = torch.rand(batch_size, num_frames, device=device)  # Shape: (batch_size, num_frames)
            
            # Linear interpolation between noise and data at time t
            t_expanded = t.unsqueeze(-1)  # Shape: (batch_size, num_frames, 1)
            x_t = noise + (x - noise) * t_expanded
            
            # Target velocities (from noise to data)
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
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.6f}")
    
    return losses

def main(args):
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create dataset
    if args.dataset_type == 'constant':
        point = torch.tensor([args.constant_x, args.constant_y])
        data_generator = ConstantPointGenerator(point, sequence_length=args.sequence_length)
    elif args.dataset_type == 'alternating':
        point1 = torch.tensor([args.point1_x, args.point1_y])
        point2 = torch.tensor([args.point2_x, args.point2_y])
        data_generator = AlternatingPointsGenerator(point1, point2, sequence_length=args.sequence_length)
    else:  # uniform_sine
        data_generator = UniformSineGenerator(sequence_length=args.sequence_length, amplitude=args.amplitude)
    
    dataset = SequenceDataset(data_generator, size=args.dataset_size)
    train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    
    # Create model and optimizer
    model = BidirectionalTransformer(
        frame_dim=2,  # Each frame is 2D
        sequence_length=args.sequence_length,
        hidden_dim=args.hidden_dim,
        time_embed_dim=args.time_embed_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        use_causal_mask=args.autoregressive
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    
    # Create directories if they don't exist
    os.makedirs("models", exist_ok=True)
    os.makedirs("visuals", exist_ok=True)

    # Train the model
    losses = train_diffusion_forcing(model, train_loader, optimizer, device, num_epochs=args.num_epochs)
    
    # Plot and save the loss curve
    plot_and_save_loss(losses, save_path=f"visuals/diffusion_forcing_bidirectional_transformer_seq{args.sequence_length}_h{args.hidden_dim}_l{args.num_layers}_heads{args.num_heads}_loss.png")
    
    # Save the model
    # Save with pickle protocol 2 for better compatibility
    model_name = f"diffusion_forcing_{'autoregressive' if args.autoregressive else 'bidirectional'}_transformer_seq{args.sequence_length}_h{args.hidden_dim}_l{args.num_layers}_heads{args.num_heads}.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'losses': losses,
        'args': args  # Save configuration
    }, f"models/{model_name}", _use_new_zipfile_serialization=False)
    
    print(f"Training completed. Model saved as '{model_name}'")
    print("Loss plot saved as 'visuals/training_loss.png'")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train a Bidirectional Transformer with diffusion forcing')
    
    # Model parameters
    parser.add_argument('--hidden_dim', type=int, default=128, help='Hidden dimension of the transformer')
    parser.add_argument('--time_embed_dim', type=int, default=128, help='Time embedding dimension')
    parser.add_argument('--num_layers', type=int, default=3, help='Number of transformer layers')
    parser.add_argument('--num_heads', type=int, default=4, help='Number of attention heads')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    parser.add_argument('--autoregressive', action='store_true', help='Use causal masking for autoregressive behavior')
    
    # Training parameters
    parser.add_argument('--batch_size', type=int, default=128, help='Training batch size')
    parser.add_argument('--learning_rate', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--num_epochs', type=int, default=300, help='Number of training epochs')
    
    # Dataset parameters
    parser.add_argument('--dataset_type', type=str, default='uniform_sine', choices=['uniform_sine', 'constant', 'alternating'], help='Type of dataset to use')
    parser.add_argument('--sequence_length', type=int, default=5, help='Length of sequences')
    parser.add_argument('--amplitude', type=float, default=1.0, help='Amplitude of sine waves (for uniform_sine)')
    parser.add_argument('--constant_x', type=float, default=1.0, help='X coordinate for constant point (for constant)')
    parser.add_argument('--constant_y', type=float, default=1.0, help='Y coordinate for constant point (for constant)')
    parser.add_argument('--point1_x', type=float, default=1.0, help='X coordinate for first point (for alternating)')
    parser.add_argument('--point1_y', type=float, default=1.0, help='Y coordinate for first point (for alternating)')
    parser.add_argument('--point2_x', type=float, default=-1.0, help='X coordinate for second point (for alternating)')
    parser.add_argument('--point2_y', type=float, default=-1.0, help='Y coordinate for second point (for alternating)')
    parser.add_argument('--dataset_size', type=int, default=1000, help='Number of training sequences')
    
    args = parser.parse_args()
    main(args)
