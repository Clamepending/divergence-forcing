import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

def plot_and_save_loss(losses, save_path='visuals/training_loss.png'):
    """Plot and save the training loss curve."""
    plt.figure(figsize=(10, 5))
    plt.plot(losses, label='Training Loss')
    plt.title('Training Loss Over Time')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def create_trajectory_animation(trajectories, save_path='visuals/trajectory.gif'):
    """Create animation of trajectory evolution.
    
    Args:
        trajectories: numpy array of shape [num_steps, num_samples, sequence_length, 2]
        save_path: path to save the gif
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    colors = plt.cm.rainbow(np.linspace(0, 1, trajectories.shape[1]))
    
    def init():
        ax.clear()
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.grid(True)
        return []
    
    def update(frame):
        ax.clear()
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.grid(True)
        
        for i in range(trajectories.shape[1]):  # For each sample
            sequence = trajectories[frame, i]
            color = colors[i]
            
            # Plot lines connecting points
            ax.plot(sequence[:, 0], sequence[:, 1], alpha=0.3, 
                   color=color, linestyle='--')
            
            # Plot points - only first point has outline
            for j in range(sequence.shape[0]):
                ax.scatter(sequence[j, 0], sequence[j, 1], 
                         alpha=0.6, s=100,
                         facecolor=color,
                         edgecolor='black' if j == 0 else 'none',
                         linewidth=2)
            
        ax.set_title(f't = {frame/(trajectories.shape[0]-1):.2f}')
        return []
    
    anim = FuncAnimation(
        fig, update, init_func=init, frames=trajectories.shape[0],
        interval=50, blit=True
    )
    
    writer = PillowWriter(fps=20)
    anim.save(save_path, writer=writer)
    plt.close()

def plot_trajectory_states(trajectories, num_samples, save_path='visuals/sampled_trajectories.png', method_name="", gap_value=None):
    """Plot initial, intermediate and final states of trajectories.
    
    Args:
        method_name: Name of the sampling method for the title
        gap_value: Sequential noise gap value for the title
    """
    num_steps = trajectories.shape[0] - 1
    plt.figure(figsize=(15, 5))
    
    # Generate colors for sequences
    colors = plt.cm.rainbow(np.linspace(0, 1, num_samples))
    
    # Plot states at different times
    for idx, (t_idx, title) in enumerate([
        (0, 'Initial Noise'),
        (num_steps // 2, f'Intermediate (t={0.5:.2f})'),
        (-1, 'Final Samples')
    ], 1):
        plt.subplot(1, 3, idx)
        
        for i in range(num_samples):
            sequence = trajectories[t_idx, i]
            color = colors[i]
            
            # Plot connecting lines
            plt.plot(sequence[:, 0], sequence[:, 1], alpha=0.3, 
                    color=color, linestyle='--')
            
            # Plot points - only first point has outline
            for j in range(sequence.shape[0]):
                plt.scatter(sequence[j, 0], sequence[j, 1],
                          alpha=0.6, s=100,
                          facecolor=color,
                          edgecolor='black' if j == 0 else 'none',
                          linewidth=2)
        
        plt.title(title)
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.grid(True)
        plt.xlim(-3, 3)
        plt.ylim(-3, 3)
    
    if method_name and gap_value is not None:
        plt.suptitle(f"{method_name} (Sequential Gap = {gap_value:.2f})", y=1.05)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def create_AR_animation(trajectories, save_path='visuals/ar_sampling.gif'):
    """Create animation showing autoregressive generation.
    
    Args:
        trajectories: numpy array of shape [num_steps, num_samples, sequence_length, frame_dim]
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    colors = plt.cm.rainbow(np.linspace(0, 1, trajectories.shape[1]))
    
    def init():
        ax.clear()
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.grid(True)
        return []
    
    def update(frame):
        ax.clear()
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.grid(True)
        
        # For each sequence
        for i in range(trajectories.shape[1]):
            sequence = trajectories[frame, i]
            color = colors[i]
            
            # Plot connecting lines
            ax.plot(sequence[:, 0], sequence[:, 1], alpha=0.3, 
                   color=color, linestyle='--')
            
            # Calculate which frame is currently being denoised
            total_steps = trajectories.shape[0] - 1  # -1 for initial state
            sequence_length = trajectories.shape[2]
            steps_per_frame = total_steps // sequence_length
            current_frame = min(frame // steps_per_frame, sequence_length - 1)
            
            # Plot points - highlight the frame being denoised
            for j in range(sequence_length):
                if j <= current_frame:
                    # Denoised or currently denoising frames
                    ax.scatter(sequence[j, 0], sequence[j, 1],
                             alpha=0.6, s=100,
                             facecolor=color,
                             edgecolor='black' if j == current_frame else 'none',
                             linewidth=2)
                else:
                    # Still noise frames
                    ax.scatter(sequence[j, 0], sequence[j, 1],
                             alpha=0.3, s=100,
                             color='gray',
                             marker='x')
        
        # Add timestep to title
        if frame == 0:
            ax.set_title('Initial Noise')
        else:
            current_frame = (frame - 1) // steps_per_frame
            current_step = (frame - 1) % steps_per_frame
            ax.set_title(f'Denoising frame {current_frame + 1}: step {current_step + 1}/{steps_per_frame}')
        
        return []
    
    anim = FuncAnimation(
        fig, update, init_func=init, frames=trajectories.shape[0],
        interval=50, blit=True
    )
    
    writer = PillowWriter(fps=20)
    anim.save(save_path, writer=writer)
    plt.close()

def create_causal_noise_animation(trajectories, noise_levels, save_path='visuals/causal_noise_sampling.gif', method_name="", gap_value=None):
    """Create animation showing cascading denoising pattern.
    
    Args:
        trajectories: numpy array of shape [num_steps, num_samples, sequence_length, frame_dim]
        noise_levels: numpy array of shape [num_steps, num_samples, sequence_length]
        method_name: Name of the sampling method for the title
        gap_value: Sequential noise gap value for the title
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    colors = plt.cm.rainbow(np.linspace(0, 1, trajectories.shape[1]))
    
    def init():
        ax.clear()
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.grid(True)
        return []
    
    def update(frame):
        ax.clear()
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.grid(True)
        
        # For each sequence
        for i in range(trajectories.shape[1]):
            sequence = trajectories[frame, i]
            color = colors[i]
            
            # Plot connecting lines
            ax.plot(sequence[:, 0], sequence[:, 1], alpha=0.3, 
                   color=color, linestyle='--')
            
            # Plot points with noise indicators
            for j in range(sequence.shape[0]):
                noise = noise_levels[frame, i, j]
                # Point gets more opaque as noise decreases
                ax.scatter(sequence[j, 0], sequence[j, 1],
                         alpha=0.6 + 0.4 * (1 - noise),  # More opaque when clean
                         s=100,
                         facecolor=color,
                         edgecolor='black' if noise > 0 else 'none',  # Outline if still noisy
                         linewidth=2)
                # Add noise level text
                ax.text(sequence[j, 0], sequence[j, 1] + 0.2, 
                       f'{noise:.2f}', ha='center', va='bottom')
        
        # Add frame number and method info
        title = f'Step {frame}/{trajectories.shape[0]-1}'
        if method_name and gap_value is not None:
            title = f'{method_name} (Gap = {gap_value:.2f})\n{title}'
        ax.set_title(title)
        
        return []
    
    anim = FuncAnimation(
        fig, update, init_func=init, frames=trajectories.shape[0],
        interval=50, blit=True
    )
    
    writer = PillowWriter(fps=20)
    anim.save(save_path, writer=writer)
    plt.close()