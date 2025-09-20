import torch
import os
import numpy as np
from model import BidirectionalMLP
from utils import plot_trajectory_states, plot_trajectory_progression

def sample_trajectories(
    model: BidirectionalMLP,
    num_samples: int = 10,
    num_steps: int = 100,
    sequence_length: int = 5,
    frame_dim: int = 2,
    device: torch.device = None
) -> np.ndarray:
    """Sample trajectories from noise to data space.
    
    Args:
        model (BidirectionalMLP): Trained model
        num_samples (int): Number of trajectories to sample
        num_steps (int): Number of steps for Euler integration
        sequence_length (int): Number of frames in each sequence
        frame_dim (int): Dimension of each frame
        device (torch.device): Device to run on
        
    Returns:
        np.ndarray: Trajectories of shape [num_steps+1, num_samples, sequence_length, frame_dim]
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model.eval()
    
    # Generate initial noise
    noise = torch.randn(num_samples, sequence_length, frame_dim).to(device)
    
    # Sample trajectories at different time steps
    trajectories = []
    with torch.no_grad():
        current = noise.clone()
        dt = 1.0 / num_steps
        
        for step in range(num_steps + 1):  # +1 to include final state
            t = torch.full((num_samples,), step * dt, device=device)
            if step > 0:
                velocity = model(current, t)
                current = current + velocity * dt
            trajectories.append(current.cpu().numpy())
    
    return np.stack(trajectories)  # Shape: [num_steps+1, num_samples, sequence_length, frame_dim]

def main():
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    model = BidirectionalMLP(frame_dim=2, hidden_dim=128, num_hidden_layers=4).to(device)
    checkpoint = torch.load("models/bidirectional_mlp_model.pt", weights_only=False)  # For PyTorch 2.6+ compatibility
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Create visuals directory
    os.makedirs("visuals", exist_ok=True)
    
    # Sample trajectories
    trajectories = sample_trajectories(
        model,
        num_samples=3,
        num_steps=100,
        sequence_length=5,
        frame_dim=2,
        device=device
    )
    
    # Create visualizations
    plot_trajectory_states(trajectories, num_samples=3)
    plot_trajectory_progression(trajectories, num_samples=3)
    
    print("Visualizations saved as:")
    print("- 'visuals/sampled_trajectories.png'")
    print("- 'visuals/trajectory_progression.png'")

if __name__ == "__main__":
    main()