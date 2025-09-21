import torch
import os
import numpy as np
from model import BidirectionalMLP
from utils import plot_trajectory_states, create_trajectory_animation

def sample_trajectories_lockstep(
    model: BidirectionalMLP,
    num_samples: int,
    num_steps: int = 100,
    sequence_length: int = 5,
    frame_dim: int = 2,
    device: torch.device = None
) -> np.ndarray:
    """Sample trajectories from noise to data space."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model.eval()
    noise = torch.randn(num_samples, sequence_length, frame_dim).to(device)
    
    trajectories = []
    with torch.no_grad():
        current = noise.clone()
        dt = 1.0 / num_steps
        
        for step in range(num_steps + 1):
            t = torch.full((num_samples,), step * dt, device=device)
            if step > 0:
                velocity = model(current, t)
                current = current + velocity * dt
            trajectories.append(current.cpu().numpy())
    
    return np.stack(trajectories)

def main():
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    model = BidirectionalMLP(frame_dim=2, hidden_dim=512, num_hidden_layers=5).to(device)
    checkpoint = torch.load("models/bidirectional_mlp_model.pt", weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Create visuals directory
    os.makedirs("visuals", exist_ok=True)
    
    num_samples = 5
    
    # Sample trajectories
    trajectories = sample_trajectories_lockstep(
        model,
        num_samples=num_samples,
        num_steps=100,
        sequence_length=5,
        frame_dim=2,
        device=device
    )
    
    # Create visualizations
    exp_name = "constant_seq5_h512_l5"  # Match your experiment name
    plot_trajectory_states(
        trajectories, 
        num_samples=num_samples,
        save_path=f'visuals/{exp_name}_trajectories.png'
    )
    create_trajectory_animation(
        trajectories,
        save_path=f'visuals/{exp_name}_animation.gif'
    )
    
    print(f"\nVisualizations saved as:")
    print(f"- visuals/{exp_name}_trajectories.png")
    print(f"- visuals/{exp_name}_animation.gif")

if __name__ == "__main__":
    main()