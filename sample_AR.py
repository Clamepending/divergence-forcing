import torch
import os
import numpy as np
from model import BidirectionalMLP
from ar_transformer import AR_Transformer
from bidirectional_transformer import BidirectionalTransformer
from utils import create_AR_animation

def sample_trajectories_AR(
    model,
    num_samples: int = 3,
    num_steps: int = 100,
    sequence_length: int = 5,
    frame_dim: int = 2,
    device: torch.device = None
) -> np.ndarray:
    """Sample trajectories autoregressively, one frame at a time.
    
    Process:
    1. Start with sequence of all noise
    2. Denoise first frame while keeping others as noise
    3. Denoise second frame while using first clean frame as context
    4. Continue until all frames are denoised
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model.eval()
    
    # Storage for visualization frames
    vis_frames = []
    
    # Start with all noise
    sequence = torch.randn(num_samples, sequence_length, frame_dim).to(device)
    vis_frames.append(sequence.detach().cpu().numpy().copy())
    
    # Denoise one frame at a time
    for frame_idx in range(sequence_length):
        # Run denoising steps for current frame
        dt = 1.0 / num_steps
        
        with torch.no_grad():
            for step in range(num_steps):
                t = torch.full((num_samples,), step * dt, device=device)
                velocity = model(sequence, t)
                
                # Only update current frame
                sequence[:, frame_idx:frame_idx+1, :] += velocity[:, frame_idx:frame_idx+1, :] * dt
                
                # Save state for visualization (make a deep copy)
                vis_frames.append(sequence.detach().cpu().numpy().copy())
    
    return np.stack(vis_frames)

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Sample from model autoregressively')
    parser.add_argument('--model_path', type=str, required=True,
                      help='Path to saved model checkpoint')
    parser.add_argument('--output_name', type=str, default='autoregressive_sampling',
                      help='Name for output file (without extension)')
    parser.add_argument('--num_samples', type=int, default=3,
                      help='Number of sequences to sample')
    parser.add_argument('--num_steps', type=int, default=50,
                      help='Number of denoising steps per frame')
    args = parser.parse_args()
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    model = AR_Transformer(
        frame_dim=2,
        sequence_length=5,
        hidden_dim=128,
        time_embed_dim=16,
        num_layers=3,
        num_heads=4
    ).to(device)
    
    checkpoint = torch.load(args.model_path, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Create visuals directory
    os.makedirs("visuals", exist_ok=True)
    
    # Sample trajectories
    trajectories = sample_trajectories_AR(
        model,
        num_samples=args.num_samples,
        num_steps=args.num_steps,
        sequence_length=5,
        frame_dim=2,
        device=device
    )
    print(trajectories.shape)
    
    # Create visualization
    output_path = f'visuals/{args.output_name}.gif'
    create_AR_animation(
        trajectories,
        save_path=output_path
    )
    
    print(f"\nVisualization saved as: {output_path}")

if __name__ == "__main__":
    main()