import torch
import numpy as np
import matplotlib.pyplot as plt
from teacher_forcing import ACDiT2D_Base
from diffusers import DDPMScheduler
import os

def sample_trajectories_acdit2d(
    model,
    num_samples: int = 5,
    num_steps: int = 50,
    sequence_length: int = 5,
    frame_dim: int = 2,
    device: torch.device = None
) -> np.ndarray:
    """Sample trajectories using ACDiT2D model.
    
    Args:
        model: Trained ACDiT2D model
        num_samples: Number of trajectories to generate
        num_steps: Number of denoising steps
        sequence_length: Length of sequences to generate
        frame_dim: Dimension of each frame (should be 2 for 2D)
        device: Device to run on
        
    Returns:
        np.ndarray: Generated trajectories of shape (num_samples, sequence_length, frame_dim)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model.eval()
    
    # Create scheduler
    scheduler = DDPMScheduler(
        num_train_timesteps=1000,
        beta_start=0.0001,
        beta_end=0.02,
        beta_schedule="linear",
        prediction_type="epsilon"
    )
    
    # Create class labels (using null class for unconditional generation)
    y = torch.tensor([model.num_classes] * num_samples, device=device)
    
    # Generate samples
    with torch.no_grad():
        samples = model.sample(
            y=y,
            scheduler=scheduler,
            num_inference_steps=num_steps,
            cfg=1.0,  # No classifier-free guidance
            target_shape=(num_samples, sequence_length, frame_dim),
            dtype=torch.float32
        )
    
    return samples.cpu().numpy()

def visualize_trajectories(trajectories, save_path=None):
    """Visualize the generated trajectories.
    
    Args:
        trajectories: Array of shape (num_samples, sequence_length, 2)
        save_path: Path to save the plot
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    
    num_samples = trajectories.shape[0]
    colors = plt.cm.tab10(np.linspace(0, 1, num_samples))
    
    for i in range(num_samples):
        traj = trajectories[i]
        x = traj[:, 0]
        y = traj[:, 1]
        
        # Plot trajectory
        ax.plot(x, y, 'o-', color=colors[i], alpha=0.7, linewidth=2, 
                markersize=6, label=f'Trajectory {i+1}')
        
        # Mark start and end points
        ax.plot(x[0], y[0], 's', color=colors[i], markersize=10, 
                markeredgecolor='black', markeredgewidth=1)
        ax.plot(x[-1], y[-1], '^', color=colors[i], markersize=10, 
                markeredgecolor='black', markeredgewidth=1)
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title('Generated 2D Trajectories (ACDiT2D)')
    ax.grid(True, alpha=0.3)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")
    else:
        plt.show()
    
    plt.close()

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load the trained model
    model_path = "models/acdit2d_base_seq5_cpg.pt"
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}. Please train the model first.")
        return
    
    # Create model and load weights
    model = ACDiT2D_Base(
        frame_dim=2,
        sequence_length=5,
    ).to(device)
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    print(f"Model loaded from {model_path}")
    
    # Generate trajectories
    print("Generating trajectories...")
    trajectories = sample_trajectories_acdit2d(
        model=model,
        num_samples=1,
        num_steps=1000,
        sequence_length=5,
        frame_dim=2,
        device=device
    )
    
    print(f"Generated trajectories shape: {trajectories.shape}")
    print(f"Sample trajectory:\n{trajectories[0]}")
    
    # Create visuals directory if it doesn't exist
    os.makedirs("visuals", exist_ok=True)
    
    # Visualize trajectories
    visualize_trajectories(
        trajectories, 
        save_path="visuals/acdit2d_cpg_generated_trajectories.png"
    )
    
    print("Sampling completed!")

if __name__ == "__main__":
    main() 