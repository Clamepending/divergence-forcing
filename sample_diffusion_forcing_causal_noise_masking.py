import torch
import os
import numpy as np
from model import BidirectionalMLP
from ar_transformer import AR_Transformer
from bidirectional_transformer import BidirectionalTransformer
from utils import create_causal_noise_animation, plot_trajectory_states

def sample_trajectories_causal_noise_masking(
    model,
    num_samples: int = 3,
    sequence_length: int = 5,
    frame_dim: int = 2,
    sequential_noise_gap: float = 0.4,  # Start next frame when previous reaches this noise level
    num_denoising_steps: int = 100,  # Number of steps to go from t=1 to t=0
    device: torch.device = None
) -> np.ndarray:
    """Sample trajectories with cascading denoising pattern.
    
    Each frame starts denoising when the previous frame reaches sequential_noise_gap noise level.
    Frame 0 starts immediately, then frames cascade like a wave.
    
    Args:
        sequential_noise_gap: Controls how quickly the denoising cascades.
            Lower values (e.g. 0.3) = faster cascade, more parallel
            Higher values (e.g. 0.7) = slower cascade, more sequential
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model.eval()
    dt = 1.0 / num_denoising_steps  # Step size for denoising
    
    # Initialize sequence with noise
    sequence = torch.randn(num_samples, sequence_length, frame_dim).to(device)
    
    # Track noise level (t) for each frame
    # Start at t=1.0 (full noise) for all frames
    noise_levels = torch.ones(num_samples, sequence_length, device=device)
    
    # Storage for visualization frames and noise levels
    vis_frames = [sequence.detach().cpu().numpy().copy()]
    historical_noise_levels = [noise_levels.detach().cpu().numpy().copy()]
    
    with torch.no_grad():
        step = 0
        while not torch.all(noise_levels == 0):  # Continue until all frames are fully denoised
            step += 1
            # Construct update mask:
            # - Frame 0 always updates if not done
            # - Frame i updates if frame i-1 has reached sequential_noise_gap
            update_mask = torch.zeros_like(noise_levels, dtype=torch.bool)
            update_mask[:, 0] = noise_levels[:, 0] > 0  # Frame 0 updates if not done
            
            for i in range(1, sequence_length):
                # Frame i updates if:
                # 1. Previous frame reached the gap threshold
                # 2. This frame still has noise (t > 0)
                update_mask[:, i] = (noise_levels[:, i-1] <= sequential_noise_gap) & (noise_levels[:, i] > 0)
            
            # Get model prediction
            velocity = model(sequence, noise_levels)
            
            # Update sequence and noise levels using the mask
            sequence = torch.where(
                update_mask.unsqueeze(-1),  # Expand mask to match sequence dimensions
                sequence + velocity * dt,    # Updated value
                sequence                     # Keep old value
            )
            
            noise_levels = torch.where(
                update_mask,
                torch.maximum(torch.tensor(0.0, device=device), noise_levels - dt),  # Updated value
                noise_levels                                                         # Keep old value
            )
            
            # Save for visualization
            vis_frames.append(sequence.detach().cpu().numpy().copy())
            historical_noise_levels.append(noise_levels.detach().cpu().numpy().copy())
            
            # Early stop if all frames are done
            if torch.all(noise_levels == 0):
                break
    
    return np.stack(vis_frames), np.stack(historical_noise_levels)

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Sample from model with causal noise masking')
    parser.add_argument('--model_path', type=str, required=True,
                      help='Path to saved model checkpoint')
    parser.add_argument('--output_name', type=str, default='diffusion_forcing_causal_noise_masking',
                      help='Name for output file (without extension)')
    parser.add_argument('--num_samples', type=int, default=3,
                      help='Number of sequences to sample')
    parser.add_argument('--sequential_noise_gap', type=float, default=0.7,
                      help='Start denoising next frame when previous frame reaches this noise level (0 to 1)')
    parser.add_argument('--num_denoising_steps', type=int, default=100,
                      help='Number of steps to go from t=1 to t=0')
    args = parser.parse_args()
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    # Load model configuration from checkpoint
    checkpoint = torch.load(args.model_path, weights_only=False)
    model_args = checkpoint['args']
    
    model = BidirectionalTransformer(
        frame_dim=2,
        sequence_length=model_args.sequence_length,
        hidden_dim=model_args.hidden_dim,
        time_embed_dim=model_args.time_embed_dim,
        num_layers=model_args.num_layers,
        num_heads=model_args.num_heads,
        dropout=model_args.dropout
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Create visuals directory
    os.makedirs("visuals", exist_ok=True)
    
    # Sample trajectories
    # Get sequence length from saved model args
    model_args = checkpoint['args']
    sequence_length = model_args.sequence_length
    
    trajectories, noise_levels = sample_trajectories_causal_noise_masking(
        model,
        num_samples=args.num_samples,
        sequence_length=sequence_length,
        frame_dim=2,
        sequential_noise_gap=args.sequential_noise_gap,
        num_denoising_steps=args.num_denoising_steps,
        device=device
    )
    print(f"Trajectories shape: {trajectories.shape}")
    print(f"Noise levels shape: {noise_levels.shape}")
    
    # Create animation
    gif_path = f'visuals/{args.output_name}_gap{args.sequential_noise_gap:.2f}.gif'
    create_causal_noise_animation(
        trajectories,
        noise_levels,
        save_path=gif_path,
        method_name="Diffusion Forcing with Causal Noise Masking",
        gap_value=args.sequential_noise_gap
    )
    
    # Create static visualization of key frames
    states_path = f'visuals/{args.output_name}_gap{args.sequential_noise_gap:.2f}_states.png'
    plot_trajectory_states(
        trajectories,
        args.num_samples,
        save_path=states_path,
        method_name="Diffusion Forcing with Causal Noise Masking",
        gap_value=args.sequential_noise_gap
    )
    
    print(f"\nAnimation saved as: {gif_path}")
    print(f"State plots saved as: {states_path}")

if __name__ == "__main__":
    main()
