import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import os
from dataset import SequenceDataset, UniformSineGenerator
from utils import plot_and_save_loss
from model import BidirectionalMLP

def train(
    model: BidirectionalMLP,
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
            
            # Sample random times
            t = torch.rand(batch_size, device=device)  # Shape: (batch_size,)
            
            # Linear interpolation between noise and data at time t
            t_expanded = t.view(batch_size, 1, 1)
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

def main():
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create dataset
    data_generator = UniformSineGenerator(sequence_length=5, amplitude=1.0)
    dataset = SequenceDataset(data_generator, size=1000)
    train_loader = DataLoader(dataset, batch_size=128, shuffle=True)
    
    # Create model and optimizer
    model = BidirectionalMLP(
        frame_dim=2,  # Each frame is 2D
        hidden_dim=128,
        num_hidden_layers=4
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    # Create directories if they don't exist
    os.makedirs("models", exist_ok=True)
    os.makedirs("visuals", exist_ok=True)

    # Train the model
    losses = train(model, train_loader, optimizer, device)
    
    # Plot and save the loss curve
    plot_and_save_loss(losses)
    
    # Save the model
    # Save with pickle protocol 2 for better compatibility
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'losses': losses
    }, "models/bidirectional_mlp_model.pt", _use_new_zipfile_serialization=False)
    
    print("Training completed. Model saved as 'bidirectional_mlp_model.pt'")
    print("Loss plot saved as 'visuals/training_loss.png'")

if __name__ == "__main__":
    main()