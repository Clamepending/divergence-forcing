import matplotlib.pyplot as plt
import torch
from dataset import SequenceDataset, ConstantPointGenerator, SineWaveGenerator, UniformSineGenerator

def visualize_datasets(datasets, titles, num_sequences=5, save_path='visuals/dataset_visualization.png'):
    """Visualize multiple datasets side by side.
    
    Args:
        datasets (list): List of SequenceDataset objects
        titles (list): List of titles for each dataset
        num_sequences (int): Number of sequences to plot from each dataset
        save_path (str): Path to save the visualization
    """
    plt.figure(figsize=(15, 5))
    
    for idx, (dataset, title) in enumerate(zip(datasets, titles), 1):
        plt.subplot(1, len(datasets), idx)
        
        # Plot sequences with different colors for better visibility
        for i in range(num_sequences):
            sequence = dataset[i]
            color = plt.cm.viridis(i / num_sequences)  # Use viridis colormap for better distinction
            
            # Plot lines with lower alpha for better overlap visibility
            plt.plot(sequence[:, 0], sequence[:, 1], alpha=0.3, color=color)
            
            # Plot points with higher alpha and smaller size
            plt.scatter(sequence[:, 0], sequence[:, 1], alpha=0.6, s=20, 
                       color=color, label=f'Seq {i+1}')
            
            # Highlight start points with larger markers
            plt.scatter(sequence[0, 0], sequence[0, 1], alpha=1.0, s=50,
                       color=color, marker='*')
        
        plt.title(f'{title}\n({num_sequences} samples)')
        plt.xlabel('X')
        plt.ylabel('Y')
        if idx == len(datasets):  # Only show legend for last plot to save space
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Dataset visualization saved as '{save_path}'")

if __name__ == "__main__":
    import os
    
    # Ensure visuals directory exists
    os.makedirs('visuals', exist_ok=True)
    
    # Create datasets
    point = torch.tensor([1.0, 1.0])
    const_gen = ConstantPointGenerator(point)
    const_dataset = SequenceDataset(const_gen, size=100)
    
    sine_gen = SineWaveGenerator(amplitude=1.0, frequency=1.0)
    sine_dataset = SequenceDataset(sine_gen, size=100)
    
    uniform_sine_gen = UniformSineGenerator(sequence_length=5, amplitude=1.0)
    uniform_sine_dataset = SequenceDataset(uniform_sine_gen, size=100)
    
    # Visualization parameters
    num_samples_to_show = 100  # Adjust this number to show more or fewer samples
    
    # Visualize all datasets
    datasets = [const_dataset, sine_dataset, uniform_sine_dataset]
    titles = ['Constant Point', 'Sine Wave', 'Uniform Sine']
    visualize_datasets(datasets, titles, num_sequences=num_samples_to_show)
