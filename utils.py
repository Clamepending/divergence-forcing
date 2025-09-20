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
        for i in range(trajectories.shape[1]):  # For each sample
            sequence = trajectories[frame, i]
            ax.scatter(sequence[:, 0], sequence[:, 1], alpha=0.6, s=50)
            ax.plot(sequence[:, 0], sequence[:, 1], alpha=0.3)
            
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
    
    # Plot initial noise distribution
    plt.subplot(131)
    for i in range(num_samples):
        sequence = trajectories[0, i]
        plt.scatter(sequence[:, 0], sequence[:, 1], alpha=0.6, s=50)
        plt.plot(sequence[:, 0], sequence[:, 1], alpha=0.3)
    plt.title('Initial Noise')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.grid(True)
    plt.xlim(-3, 3)
    plt.ylim(-3, 3)
    
    # Plot intermediate state
    mid_idx = num_steps // 2
    plt.subplot(132)
    for i in range(num_samples):
        sequence = trajectories[mid_idx, i]
        plt.scatter(sequence[:, 0], sequence[:, 1], alpha=0.6, s=50)
        plt.plot(sequence[:, 0], sequence[:, 1], alpha=0.3)
    plt.title(f'Intermediate (t={mid_idx/num_steps:.2f})')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.grid(True)
    plt.xlim(-3, 3)
    plt.ylim(-3, 3)
    
    # Plot final samples
    plt.subplot(133)
    for i in range(num_samples):
        sequence = trajectories[-1, i]
        plt.scatter(sequence[:, 0], sequence[:, 1], alpha=0.6, s=50)
        plt.plot(sequence[:, 0], sequence[:, 1], alpha=0.3)
    plt.title('Final Samples')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.grid(True)
    plt.xlim(-3, 3)
    plt.ylim(-3, 3)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()