import torch
import matplotlib.pyplot as plt
from model import FlowMatchingModel
import numpy as np

def visualize_trajectories(
    model: FlowMatchingModel,
    num_samples: int = 10,
    num_steps: int = 100,
    device: torch.device = None
):
    """Visualize trajectories from noise to data space.
    
    Args:
        model (FlowMatchingModel): Trained model
        num_samples (int): Number of trajectories to visualize
        num_steps (int): Number of steps for Euler integration
        device (torch.device): Device to run on
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model.eval()
    
    # Generate initial noise
    noise = torch.randn(num_samples, 5, 2).to(device)  # (batch_size, sequence_length, 2)
    
    # Sample trajectories
    with torch.no_grad():
        samples = model.sample(noise, num_steps=num_steps)
    
    # Move to CPU for plotting
    samples = samples.cpu().numpy()
    noise = noise.cpu().numpy()
    
    # Plot trajectories
    plt.figure(figsize=(12, 6))
    
    # Plot initial noise points
    plt.subplot(1, 2, 1)
    for i in range(num_samples):
        plt.scatter(noise[i, :, 0], noise[i, :, 1], alpha=0.5, label=f'Sequence {i+1}')
        plt.plot(noise[i, :, 0], noise[i, :, 1], alpha=0.3)
    plt.title('Initial Noise Distribution')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.legend()
    plt.grid(True)
    
    # Plot final samples
    plt.subplot(1, 2, 2)
    for i in range(num_samples):
        plt.scatter(samples[i, :, 0], samples[i, :, 1], alpha=0.5, label=f'Sequence {i+1}')
        plt.plot(samples[i, :, 0], samples[i, :, 1], alpha=0.3)
    plt.title('Generated Samples')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('trajectories.png')
    plt.close()

def main():
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    model = FlowMatchingModel(hidden_size=64).to(device)
    model.load_state_dict(torch.load("flow_matching_model.pt"))
    
    # Visualize trajectories
    visualize_trajectories(model, num_samples=10, num_steps=100, device=device)
    print("Visualization saved as 'trajectories.png'")

if __name__ == "__main__":
    main()
