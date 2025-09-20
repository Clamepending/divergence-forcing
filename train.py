import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

from dataset import SequenceDataset, SineWaveGenerator
from model import FlowMatchingModel

def train(
    model: FlowMatchingModel,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    num_epochs: int = 100
) -> list:
    """Train the flow matching model.
    
    Args:
        model (FlowMatchingModel): The model to train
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
            x = batch.to(device)
            batch_size = x.shape[0]
            
            # Sample noise from unit normal
            noise = torch.randn_like(x)
            
            # Get model predictions (velocities)
            pred_velocities = model(x, noise)
            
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
    
    # Create dataset
    data_generator = SineWaveGenerator(amplitude=1.0, frequency=2.0)
    dataset = SequenceDataset(data_generator, size=1000)
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # Create model and optimizer
    model = FlowMatchingModel(hidden_size=64).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    # Train the model
    losses = train(model, train_loader, optimizer, device)
    
    # Save the model
    torch.save(model.state_dict(), "flow_matching_model.pt")
    
if __name__ == "__main__":
    main()
