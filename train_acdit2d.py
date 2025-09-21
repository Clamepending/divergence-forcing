import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import os
from dataset import SequenceDataset, UniformSineGenerator, ConstantPointGenerator
from utils import plot_and_save_loss
from teacher_forcing import ACDiT2D_Base

def train_acdit2d(
    model: ACDiT2D_Base,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    num_epochs: int = 100
) -> list:
    """Train the ACDiT2D model for 2D sequences.
    
    Args:
        model: The ACDiT2D model to train
        train_loader: DataLoader for training data
        optimizer: The optimizer
        device: Device to train on
        num_epochs: Number of epochs to train for
        
    Returns:
        list: Training losses per epoch
    """
    losses = []
    model.train()
    
    for epoch in range(num_epochs):
        epoch_losses = []
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            # Move batch to device
            x = batch.to(device)  # Shape: (batch_size, sequence_length, frame_dim)
            batch_size = x.shape[0]
            
            # Sample random noise
            noise = torch.randn_like(x)  # Shape: (batch_size, sequence_length, frame_dim)
            
            # Sample random times
            t = torch.rand(batch_size, device=device)  # Shape: (batch_size,)
            
            # Linear interpolation between noise and data at time t
            t_expanded = t.view(batch_size, 1, 1)
            x_t = noise + (x - noise) * t_expanded
            
            # For teacher forcing, we use clean data as "clean_x" and noised data as "noised_x"
            # The model should predict velocities from noise to data
            pred_velocities = model(x, x_t, t, y=None)
            
            # Target velocities (from noise to data)
            target_velocities = x - noise
            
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
    # data_generator = UniformSineGenerator(sequence_length=5, amplitude=1.0)
    data_generator = ConstantPointGenerator(torch.Tensor((2, 3)))
    dataset = SequenceDataset(data_generator, size=1000)
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # Create model and optimizer
    model = ACDiT2D_Base(
        frame_dim=2,
        sequence_length=5,
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    
    # Create directories if they don't exist
    os.makedirs("models", exist_ok=True)
    os.makedirs("visuals", exist_ok=True)

    # Train the model
    losses = train_acdit2d(model, train_loader, optimizer, device, num_epochs=100)
    
    # Save the model
    model_path = "models/acdit2d_base_seq5_cpg.pt"
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")
    
    # Plot and save the loss curve
    plot_and_save_loss(losses, save_path="visuals/acdit2d_base_seq5_cpg_loss.png")
    
    print("Training completed!")

if __name__ == "__main__":
    main() 