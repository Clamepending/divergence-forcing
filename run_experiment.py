import argparse
import torch
from torch.utils.data import DataLoader
import os

from dataset import (
    SequenceDataset, 
    ConstantPointGenerator,
    SineWaveGenerator, 
    UniformSineGenerator
)
from model import BidirectionalMLP
from train import train
from sample import sample_trajectories
from utils import plot_trajectory_states, plot_trajectory_progression

# Map strings to generator classes
GENERATOR_MAP = {
    'constant': ConstantPointGenerator,
    'sine': SineWaveGenerator,
    'uniform_sine': UniformSineGenerator
}

def parse_args():
    parser = argparse.ArgumentParser(description='Run flow matching experiment')
    
    # Data parameters
    parser.add_argument('--generator', type=str, required=True, 
                      choices=['constant', 'sine', 'uniform_sine'],
                      help='Type of data generator to use')
    parser.add_argument('--sequence_length', type=int, default=5,
                      help='Length of sequences to generate')
    parser.add_argument('--amplitude', type=float, default=1.0,
                      help='Amplitude for generators that support it')
    parser.add_argument('--frequency', type=float, default=1.0,
                      help='Frequency for sine wave generator')
    
    # Model parameters
    parser.add_argument('--hidden_dim', type=int, default=128,
                      help='Hidden dimension of the model')
    parser.add_argument('--num_hidden_layers', type=int, default=4,
                      help='Number of hidden layers')
    
    # Training parameters
    parser.add_argument('--batch_size', type=int, default=512,
                      help='Batch size for training')
    parser.add_argument('--num_epochs', type=int, default=300,
                      help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                      help='Learning rate')
    parser.add_argument('--dataset_size', type=int, default=1000,
                      help='Number of sequences in dataset')
    
    # Sampling parameters
    parser.add_argument('--num_samples', type=int, default=3,
                      help='Number of sequences to sample')
    parser.add_argument('--num_steps', type=int, default=100,
                      help='Number of steps for Euler integration')
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create directories
    os.makedirs("models", exist_ok=True)
    os.makedirs("visuals", exist_ok=True)
    
    # Create experiment name
    exp_name = f"{args.generator}_seq{args.sequence_length}_h{args.hidden_dim}_l{args.num_hidden_layers}"
    
    # Initialize data generator
    generator_class = GENERATOR_MAP[args.generator]
    if args.generator == 'sine':
        generator = generator_class(amplitude=args.amplitude, frequency=args.frequency)
    elif args.generator == 'uniform_sine':
        generator = generator_class(sequence_length=args.sequence_length, amplitude=args.amplitude)
    else:  # constant
        point = torch.tensor([1.0, 1.0])
        generator = generator_class(point)
    
    # Create dataset and dataloader
    dataset = SequenceDataset(generator, size=args.dataset_size)
    train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    
    # Create model
    model = BidirectionalMLP(
        frame_dim=2,
        hidden_dim=args.hidden_dim,
        num_hidden_layers=args.num_hidden_layers
    ).to(device)
    
    # Create optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    
    # Train model
    print(f"\nTraining model with {args.generator} generator...")
    losses = train(model, train_loader, optimizer, device, args.num_epochs)
    
    # Save model
    model_path = f"models/{exp_name}.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'losses': losses,
        'args': vars(args)  # Save experiment parameters
    }, model_path, _use_new_zipfile_serialization=False)
    
    # Sample from model
    print(f"\nSampling from model...")
    trajectories = sample_trajectories(
        model,
        num_samples=args.num_samples,
        num_steps=args.num_steps,
        sequence_length=args.sequence_length,
        frame_dim=2,
        device=device
    )
    
    # Create visualizations
    plot_trajectory_states(
        trajectories, 
        num_samples=args.num_samples,
        save_path=f'visuals/{exp_name}_trajectories.png'
    )
    plot_trajectory_progression(
        trajectories, 
        num_samples=args.num_samples,
        save_path=f'visuals/{exp_name}_progression.png'
    )
    
    print(f"\nExperiment completed. Results saved with prefix: {exp_name}")
    print(f"- Model: {model_path}")
    print(f"- Trajectories: visuals/{exp_name}_trajectories.png")
    print(f"- Progression: visuals/{exp_name}_progression.png")

if __name__ == "__main__":
    main()
