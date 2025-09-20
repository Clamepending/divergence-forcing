import matplotlib.pyplot as plt
import numpy as np
import os

def plot_and_save_loss(losses, save_path='visuals/training_loss.png'):
    """Plot and save the training loss curve.
    
    Args:
        losses (list): List of loss values per epoch
        save_path (str): Path where to save the plot
    """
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

def plot_trajectory_states(trajectories, num_samples, save_path='visuals/sampled_trajectories.png'):
    """Plot initial, intermediate and final states of trajectories.
    
    Args:
        trajectories (np.ndarray): Shape [num_steps+1, num_samples, sequence_length, frame_dim]
        num_samples (int): Number of trajectories to plot
        save_path (str): Path where to save the plot
    """
    num_steps = trajectories.shape[0] - 1
    plt.figure(figsize=(15, 5))
    
    # Plot initial noise distribution
    plt.subplot(131)
    for i in range(num_samples):
        sequence = trajectories[0, i]  # Initial state
        plt.scatter(sequence[:, 0], sequence[:, 1], alpha=0.5, label=f'Seq {i+1}')
        plt.plot(sequence[:, 0], sequence[:, 1], alpha=0.3)
    plt.title('Initial Noise')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.grid(True)
    
    # Plot intermediate state
    mid_idx = num_steps // 2
    plt.subplot(132)
    for i in range(num_samples):
        sequence = trajectories[mid_idx, i]
        plt.scatter(sequence[:, 0], sequence[:, 1], alpha=0.5, label=f'Seq {i+1}')
        plt.plot(sequence[:, 0], sequence[:, 1], alpha=0.3)
    plt.title(f'Intermediate State (t={mid_idx/num_steps:.2f})')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.grid(True)
    
    # Plot final samples
    plt.subplot(133)
    for i in range(num_samples):
        sequence = trajectories[-1, i]  # Final state
        plt.scatter(sequence[:, 0], sequence[:, 1], alpha=0.5, label=f'Seq {i+1}')
        plt.plot(sequence[:, 0], sequence[:, 1], alpha=0.3)
    plt.title('Final Samples')
    plt.xlabel('X')
    plt.ylabel('Y')
    if i == num_samples - 1:  # Only show legend for last plot
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()

def plot_trajectory_progression(trajectories, num_samples, save_path='visuals/trajectory_progression.png'):
    """Plot progression of trajectories over multiple timesteps.
    
    Args:
        trajectories (np.ndarray): Shape [num_steps+1, num_samples, sequence_length, frame_dim]
        num_samples (int): Number of trajectories to plot
        save_path (str): Path where to save the plot
    """
    num_steps = trajectories.shape[0] - 1
    num_viz_steps = min(10, num_steps + 1)  # Show 10 steps including start and end
    step_indices = np.linspace(0, num_steps, num_viz_steps, dtype=int)
    
    plt.figure(figsize=(15, 3*((num_viz_steps+2)//3)))
    for idx, step in enumerate(step_indices):
        plt.subplot(((num_viz_steps+2)//3), 3, idx+1)
        for i in range(num_samples):
            sequence = trajectories[step, i]
            plt.scatter(sequence[:, 0], sequence[:, 1], alpha=0.5)
            plt.plot(sequence[:, 0], sequence[:, 1], alpha=0.3)
        plt.title(f't = {step/num_steps:.2f}')
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()