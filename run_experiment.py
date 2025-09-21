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
from ar_transformer import AR_Transformer
from bidirectional_transformer import BidirectionalTransformer
from train import train
from sample_lockstep import sample_trajectories_lockstep
from sample_AR import sample_trajectories_AR
from utils import plot_trajectory_states, plot_and_save_loss, create_trajectory_animation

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
    parser.add_argument('--model_type', type=str, default='mlp',
                      choices=['mlp', 'ar_transformer', 'bidirectional_transformer'],
                      help='Type of model to use (mlp, ar_transformer, or bidirectional_transformer)')
    parser.add_argument('--hidden_dim', type=int, default=512,
                      help='Hidden dimension of the model')
    parser.add_argument('--num_hidden_layers', type=int, default=5,
                      help='Number of hidden layers')
    # Transformer-specific parameters
    parser.add_argument('--time_embed_dim', type=int, default=16,
                      help='Time embedding dimension for transformer')
    parser.add_argument('--num_heads', type=int, default=2,
                      help='Number of attention heads for transformer')
    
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
    parser.add_argument('--sample_bidirectionally', action='store_true',
                      help='Use bidirectional (lockstep) sampling instead of autoregressive')
    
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
    # Create experiment name with model type
    if args.model_type == 'mlp':
        exp_name = f"{args.generator}_mlp_seq{args.sequence_length}_h{args.hidden_dim}_l{args.num_hidden_layers}"
    elif args.model_type == 'ar_transformer':
        exp_name = f"{args.generator}_autoregressive_seq{args.sequence_length}_h{args.hidden_dim}_l{args.num_hidden_layers}_heads{args.num_heads}"
    else:  # bidirectional_transformer
        exp_name = f"{args.generator}_bidirectional_seq{args.sequence_length}_h{args.hidden_dim}_l{args.num_hidden_layers}_heads{args.num_heads}"
    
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
    if args.model_type == 'mlp':
        model = BidirectionalMLP(
            frame_dim=2,
            sequence_length=args.sequence_length,
            hidden_dim=args.hidden_dim,
            num_hidden_layers=args.num_hidden_layers
        ).to(device)
    elif args.model_type == 'ar_transformer':
        model = AR_Transformer(
            frame_dim=2,
            sequence_length=args.sequence_length,
            hidden_dim=args.hidden_dim,
            time_embed_dim=args.time_embed_dim,
            num_layers=args.num_hidden_layers,
            num_heads=args.num_heads
        ).to(device)
    else:  # bidirectional_transformer
        model = BidirectionalTransformer(
            frame_dim=2,
            sequence_length=args.sequence_length,
            hidden_dim=args.hidden_dim,
            time_embed_dim=args.time_embed_dim,
            num_layers=args.num_hidden_layers,
            num_heads=args.num_heads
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
        'args': vars(args)
    }, model_path, _use_new_zipfile_serialization=False)
    
    # Plot training loss
    plot_and_save_loss(losses, f'visuals/{exp_name}_loss.png')
    
    # Sample from model
    print(f"\nSampling from model {'bidirectionally' if args.sample_bidirectionally else 'autoregressively'}...")
    
    if args.sample_bidirectionally:
        trajectories = sample_trajectories_lockstep(
            model,
            num_samples=args.num_samples,
            num_steps=args.num_steps,
            sequence_length=args.sequence_length,
            frame_dim=2,
            device=device
        )
    else:
        trajectories = sample_trajectories_AR(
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
    create_trajectory_animation(
        trajectories,
        save_path=f'visuals/{exp_name}_animation.gif'
    )
    
    print(f"\nExperiment completed. Results saved with prefix: {exp_name}")
    print(f"- Model: {model_path}")
    print(f"- Loss plot: visuals/{exp_name}_loss.png")
    print(f"- Trajectories: visuals/{exp_name}_trajectories.png")
    print(f"- Animation: visuals/{exp_name}_animation.gif")

if __name__ == "__main__":
    main()