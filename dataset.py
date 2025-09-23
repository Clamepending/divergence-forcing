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
    def __init__(self, point: torch.Tensor, sequence_length: int = 5):
        """Initialize with a constant point to repeat.
        
        Args:
            point (torch.Tensor): Shape (2,) representing a 2D point
            sequence_length (int): Length of sequence to generate
        """
        self.point = point
        self.sequence_length = sequence_length
        
    def generate_sequence(self) -> torch.Tensor:
        return self.point.repeat(self.sequence_length, 1)  # Repeat the point sequence_length times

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

class AlternatingPointsGenerator(DataGenerator):
    def __init__(self, point1: torch.Tensor, point2: torch.Tensor, sequence_length: int = 5):
        """Initialize with two points to alternate between.
        
        Args:
            point1 (torch.Tensor): Shape (2,) representing first 2D point
            point2 (torch.Tensor): Shape (2,) representing second 2D point
            sequence_length (int): Length of sequence to generate
        """
        self.point1 = point1
        self.point2 = point2
        self.sequence_length = sequence_length
        
    def generate_sequence(self) -> torch.Tensor:
        # Randomly choose which point to start with
        start_with_point1 = torch.rand(1).item() < 0.5
        
        # Create sequence by alternating points
        sequence = []
        for i in range(self.sequence_length):
            # If starting with point1: even indices get point1
            # If starting with point2: odd indices get point1
            use_point1 = (i % 2 == 0) if start_with_point1 else (i % 2 == 1)
            point = self.point1 if use_point1 else self.point2
            sequence.append(point)
            
        return torch.stack(sequence)

class UniformSineGenerator(DataGenerator):
    def __init__(self, sequence_length: int = 5, amplitude: float = 1.0):
        """Initialize uniform sine wave generator.
        
        Args:
            sequence_length (int): Length of the sequence to generate
            amplitude (float): Amplitude of the sine wave
        """
        self.sequence_length = sequence_length
        self.amplitude = amplitude
        
    def generate_sequence(self) -> torch.Tensor:
        # Sample initial x from uniform[-2,1]
        x_0 = torch.rand(1) * 3 - 2  # Uniform[-2,1]
        
        # Generate x sequence: x_i = x_0 + i/N
        i = torch.arange(self.sequence_length, dtype=torch.float32)
        x = x_0 + i / (self.sequence_length - 1)
        
        # Sample random phase from uniform[-pi, pi]
        phi = torch.rand(1) * 2 * torch.pi - torch.pi
        
        # Generate y sequence: y_i = sin(pi*x_i + phi)
        y = self.amplitude * torch.sin(torch.pi * x + phi)
        
        # Stack x and y coordinates
        return torch.stack([x, y], dim=1)

# Example usage:
if __name__ == "__main__":
    # Test generators
    point = torch.tensor([1.0, 1.0])
    const_gen = ConstantPointGenerator(point)
    sine_gen = SineWaveGenerator(amplitude=1.0, frequency=2.0)
    uniform_sine_gen = UniformSineGenerator(sequence_length=5, amplitude=1.0)
    
    # Create datasets
    const_dataset = SequenceDataset(const_gen, size=100)
    sine_dataset = SequenceDataset(sine_gen, size=100)
    uniform_sine_dataset = SequenceDataset(uniform_sine_gen, size=100)
    
    # Print shapes for verification
    print("Sequence shapes:")
    print("Constant sequence shape:", const_dataset[0].shape)
    print("Sine sequence shape:", sine_dataset[0].shape)
    print("Uniform sine sequence shape:", uniform_sine_dataset[0].shape)
