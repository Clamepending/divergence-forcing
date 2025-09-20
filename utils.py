import matplotlib.pyplot as plt
import numpy as np
import os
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
        
        # Plot each sequence
        colors = plt.cm.rainbow(np.linspace(0, 1, trajectories.shape[1]))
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

def plot_trajectory_states(trajectories, num_samples, save_path='visuals/sampled_trajectories.png'):
    """Plot initial, intermediate and final states of trajectories."""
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
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()