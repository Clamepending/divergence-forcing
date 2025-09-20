import torch
from torch.utils.data import Dataset
import numpy as np
from abc import ABC, abstractmethod

class DataGenerator(ABC):
    @abstractmethod
    def generate_sequence(self) -> torch.Tensor:
        """Generate a sequence of 2D points.
        
        Returns:
            torch.Tensor: Shape (sequence_length, 2) containing 2D points
        """
        pass

class ConstantPointGenerator(DataGenerator):
    def __init__(self, point: torch.Tensor):
        """Initialize with a constant point to repeat.
        
        Args:
            point (torch.Tensor): Shape (2,) representing a 2D point
        """
        self.point = point
        
    def generate_sequence(self) -> torch.Tensor:
        return self.point.repeat(5, 1)  # Repeat the point 5 times

class SineWaveGenerator(DataGenerator):
    def __init__(self, amplitude: float = 1.0, frequency: float = 1.0, phase: float = 0.0):
        """Initialize sine wave parameters.
        
        Args:
            amplitude (float): Amplitude of the sine wave
            frequency (float): Frequency of the sine wave
            phase (float): Phase shift of the sine wave
        """
        self.amplitude = amplitude
        self.frequency = frequency
        self.phase = phase
        
    def generate_sequence(self) -> torch.Tensor:
        t = torch.linspace(0, 1, 5)
        x = t
        y = self.amplitude * torch.sin(2 * np.pi * self.frequency * t + self.phase)
        return torch.stack([x, y], dim=1)

class SequenceDataset(Dataset):
    def __init__(self, data_generator: DataGenerator, size: int = 1000):
        """Initialize the dataset.
        
        Args:
            data_generator (DataGenerator): Generator for sequence data
            size (int): Number of sequences in the dataset
        """
        self.data_generator = data_generator
        self.size = size
        
    def __len__(self) -> int:
        return self.size
    
    def __getitem__(self, idx: int) -> torch.Tensor:
        """Get a sequence of 2D points.
        
        Args:
            idx (int): Index of the sequence
            
        Returns:
            torch.Tensor: Shape (sequence_length, 2) containing 2D points
        """
        return self.data_generator.generate_sequence()

# Example usage:
if __name__ == "__main__":
    # Example with constant point
    point = torch.tensor([1.0, 1.0])
    const_gen = ConstantPointGenerator(point)
    const_dataset = SequenceDataset(const_gen, size=100)
    
    # Example with sine wave
    sine_gen = SineWaveGenerator(amplitude=1.0, frequency=2.0)
    sine_dataset = SequenceDataset(sine_gen, size=100)
    
    # Test getting items
    print("Constant sequence shape:", const_dataset[0].shape)
    print("Sine sequence shape:", sine_dataset[0].shape)
