import torch
import math
import torch.nn as nn

class BidirectionalMLP(torch.nn.Module):
    def __init__(self, frame_dim=2, hidden_dim=64, num_hidden_layers=3):
        """Initialize model.
        
        Args:
            frame_dim (int): Dimension of each frame
            hidden_dim (int): Hidden layer dimension
            num_hidden_layers (int): Number of hidden layers
        """
        super(BidirectionalMLP, self).__init__()
        self.frame_dim = frame_dim
        self.hidden_dim = hidden_dim
        
        # First layer projects input frame
        self.projection = torch.nn.Linear(frame_dim, hidden_dim)
        self.projection_activation = torch.nn.ReLU()
        
        # Time encoding dimension
        self.time_dim = hidden_dim
        self.time_projection = torch.nn.Linear(hidden_dim, hidden_dim)
        
        # Network layers
        self.layers = torch.nn.ModuleList()
        self.layers.append(torch.nn.Linear(hidden_dim, hidden_dim))
        self.layers.append(torch.nn.ReLU())
        
        for i in range(num_hidden_layers - 1):
            self.layers.append(torch.nn.Linear(hidden_dim, hidden_dim))
            self.layers.append(torch.nn.ReLU())
        
        # Output layer
        self.layers.append(torch.nn.Linear(hidden_dim, frame_dim))

    def position_encoding(self, t):
        """Generate position encodings for time values.
        
        Args:
            t: Time tensor of shape [batch_size]
            
        Returns:
            Position encoding tensor of shape [batch_size, hidden_dim]
        """
        batch_size = t.shape[0]
        
        position_encoding = torch.zeros(batch_size, self.time_dim, device=t.device)
        
        half_dim = self.time_dim // 2
        frequencies = torch.exp(
            torch.arange(0, half_dim, device=t.device) * 
            (-math.log(10000.0) / (half_dim - 1))
        )
        
        t_expanded = t.view(batch_size, 1)
        args = t_expanded * frequencies
        
        position_encoding[:, 0::2] = torch.sin(args)
        position_encoding[:, 1::2] = torch.cos(args)
        
        return position_encoding

    def forward(self, x, t):
        """Forward pass predicting velocities.
        
        Args:
            x (torch.Tensor): Points of shape (batch_size, num_frames, frame_dim)
            t (torch.Tensor): Time of shape (batch_size,)
            
        Returns:
            torch.Tensor: Velocities of shape (batch_size, num_frames, frame_dim)
        """
        batch_size, num_frames, _ = x.shape
        
        # Project each frame independently
        x = self.projection(x)  # Shape: (batch_size, num_frames, hidden_dim)
        x = self.projection_activation(x)
        
        # Encode time
        t_encoding = self.position_encoding(t)  # Shape: (batch_size, hidden_dim)
        t_encoding = self.time_projection(t_encoding)
        
        # Add time encoding to each frame
        x = x + t_encoding.unsqueeze(1)  # Broadcasting to each frame
        
        # Pass through network layers
        for layer in self.layers:
            x = layer(x)
        
        return x
    
    def sample(self, noise: torch.Tensor, num_steps: int = 100) -> torch.Tensor:
        """Sample trajectories using Euler integration.
        
        Args:
            noise (torch.Tensor): Shape (batch_size, num_frames, frame_dim) initial noise
            num_steps (int): Number of steps for Euler integration
            
        Returns:
            torch.Tensor: Shape (batch_size, num_frames, frame_dim) containing sampled points
        """
        dt = 1.0 / num_steps
        current = noise.clone()
        
        with torch.no_grad():
            for step in range(num_steps):
                # Current time in [0, 1]
                t = torch.full((current.shape[0],), step * dt, device=current.device)
                
                # Get velocity field
                velocity = self(current, t)
                
                # Euler integration step
                current = current + velocity * dt
                
        return current