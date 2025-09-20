import torch
import torch.nn as nn

class FlowMatchingModel(nn.Module):
    def __init__(self, hidden_size: int = 64):
        """Initialize the flow matching model.
        
        Args:
            hidden_size (int): Size of the hidden state in the RNN
        """
        super().__init__()
        
        # Input size is 4: 2D point (x,y) + 2D noise (nx,ny)
        self.rnn = nn.GRU(input_size=4, hidden_size=hidden_size, num_layers=2, batch_first=True)
        
        # MLP to predict the flow (velocity field)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 2)  # Output is 2D velocity
        )
        
    def forward(self, x: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Forward pass of the model.
        
        Args:
            x (torch.Tensor): Shape (batch_size, sequence_length, 2) containing 2D points
            noise (torch.Tensor): Shape (batch_size, sequence_length, 2) containing noise samples
            
        Returns:
            torch.Tensor: Shape (batch_size, sequence_length, 2) containing predicted velocities
        """
        # Concatenate points and noise
        inputs = torch.cat([x, noise], dim=-1)
        
        # Pass through RNN
        hidden_states, _ = self.rnn(inputs)
        
        # Predict velocities using MLP
        velocities = self.mlp(hidden_states)
        
        return velocities
    
    def sample(self, noise: torch.Tensor, num_steps: int = 100) -> torch.Tensor:
        """Sample a trajectory starting from noise.
        
        Args:
            noise (torch.Tensor): Shape (batch_size, sequence_length, 2) initial noise
            num_steps (int): Number of steps for Euler integration
            
        Returns:
            torch.Tensor: Shape (batch_size, sequence_length, 2) containing sampled trajectories
        """
        dt = 1.0 / num_steps
        current = noise.clone()
        
        with torch.no_grad():
            for _ in range(num_steps):
                # Get velocity field
                velocity = self(current, noise)
                
                # Euler integration step
                current = current + velocity * dt
                
        return current
