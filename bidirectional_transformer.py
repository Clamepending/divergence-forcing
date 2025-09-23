import torch
import torch.nn as nn
import math

class TimeAdaptiveLayerNorm(nn.Module):
    def __init__(self, hidden_dim, time_embed_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # MLP to predict layernorm parameters from time embedding
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, hidden_dim * 2),  # For scale and bias
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim * 2)
        )
        
        # Default parameters (used for initialization)
        self.scale = nn.Parameter(torch.ones(hidden_dim))
        self.bias = nn.Parameter(torch.zeros(hidden_dim))
        
    def forward(self, x, time_embed):
        # Assert time embedding has correct shape
        B, L, D = x.shape
        assert time_embed.shape == (B, L, self.time_mlp[0].in_features), \
            f"Expected time embedding shape (B, L, time_embed_dim)=({B}, {L}, {self.time_mlp[0].in_features}), got {tuple(time_embed.shape)}"
        
        # Get adaptive scale and bias from time embedding
        time_params = self.time_mlp(time_embed)  # Shape: [B, L, hidden_dim * 2]
        time_scale, time_bias = time_params.chunk(2, dim=-1)  # Each shape: [B, L, hidden_dim]
        
        # Combine with learned parameters
        scale = self.scale * (1 + time_scale)  # Shape: [B, L, hidden_dim]
        bias = self.bias + time_bias  # Shape: [B, L, hidden_dim]
        
        # Apply layer normalization
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        
        x_norm = (x - mean) / torch.sqrt(var + 1e-5)
        return x_norm * scale + bias

class BidirectionalAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads=4, dropout=0.1, use_causal_mask=False):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.debug = True  # Will auto-disable after first debug print
        
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.use_causal_mask = use_causal_mask
        
        # QKV projection
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        B, L, D = x.shape
        
        # QKV projection and reshape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        
        q = q.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Compute attention scores
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        
        # Apply causal mask if enabled
        if self.use_causal_mask:
            # Create causal mask (lower triangular)
            mask = torch.triu(torch.ones(L, L, device=x.device), diagonal=1).bool()
            
            # Debug: Print mask shape and contents for first few samples
            if hasattr(self, 'debug') and self.debug:
                print("\nCausal Mask Shape:", mask.shape)
                print("Causal Mask (1 means masked/can't attend, 0 means can attend):")
                print(mask.int())
                
                # Also print attention pattern before masking
                print("\nAttention Scores before mask (first head, first batch):")
                print(torch.softmax(scores[0, 0], dim=-1))
            
            scores.masked_fill_(mask, float('-inf'))
            
            # Debug: Print masked attention pattern
            if hasattr(self, 'debug') and self.debug:
                print("\nAttention Scores after mask (first head, first batch):")
                print(torch.softmax(scores[0, 0], dim=-1))
                self.debug = False  # Only print once
        
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        
        # Combine heads and project
        x = (attn @ v).transpose(1, 2).reshape(B, L, D)
        x = self.proj(x)
        return x

class TransformerBlock(nn.Module):
    def __init__(self, hidden_dim, time_embed_dim, num_heads=4, dropout=0.1, use_causal_mask=False):
        super().__init__()
        self.ln1 = TimeAdaptiveLayerNorm(hidden_dim, time_embed_dim)
        self.attn = BidirectionalAttention(hidden_dim, num_heads, dropout, use_causal_mask)
        self.ln2 = TimeAdaptiveLayerNorm(hidden_dim, time_embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.SiLU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, x, time_embed):
        x = x + self.attn(self.ln1(x, time_embed))
        x = x + self.mlp(self.ln2(x, time_embed))
        return x

class BidirectionalTransformer(nn.Module):
    def __init__(
        self,
        frame_dim=2,
        sequence_length=5,
        hidden_dim=8,
        time_embed_dim=16,
        num_layers=3,
        num_heads=2,
        dropout=0.1,
        use_causal_mask=False
    ):
        super().__init__()
        self.frame_dim = frame_dim
        self.sequence_length = sequence_length
        self.hidden_dim = hidden_dim
        self.time_embed_dim = time_embed_dim
        
        # Input projection
        self.input_proj = nn.Linear(frame_dim, hidden_dim)
        
        # Sinusoidal positional embedding
        self.pos_embed = SinusoidalPositionEmbedding(hidden_dim, sequence_length)
        
        # Sinusoidal time embedding
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(time_embed_dim),
            nn.Linear(time_embed_dim, time_embed_dim * 2),
            nn.SiLU(),
            nn.Linear(time_embed_dim * 2, time_embed_dim)
        )
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(hidden_dim, time_embed_dim, num_heads, dropout, use_causal_mask)
            for _ in range(num_layers)
        ])
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim, frame_dim)
        
    def forward(self, x, t):
        B, L, _ = x.shape
        
        # Assert that t has the correct shape (batch_size, sequence_length)
        assert t.shape == (B, L), f"Expected timestep shape (B, L)=({B}, {L}), got {tuple(t.shape)}"
        
        # Project input and add position embeddings
        x = self.input_proj(x)  # Shape: [B, L, D]
        x = x + self.pos_embed(x)  # Add sinusoidal positional embeddings
        
        # Reshape t for embedding and embed each timestep
        t_flat = t.reshape(-1)  # Shape: [B*L]
        t_embed_flat = self.time_embed(t_flat)  # Shape: [B*L, time_embed_dim]
        t_embed = t_embed_flat.reshape(B, L, self.time_embed_dim)  # Shape: [B, L, time_embed_dim]
        
        # Apply transformer blocks
        for block in self.blocks:
            x = block(x, t_embed)
        
        # Project to velocities
        velocities = self.output_proj(x)  # Shape: [B, L, frame_dim]
        
        return velocities
    
    def sample(self, noise: torch.Tensor, num_steps: int = 100) -> torch.Tensor:
        """Sample trajectories using Euler integration."""
        dt = 1.0 / num_steps
        current = noise.clone()
        B, L, _ = current.shape
        
        with torch.no_grad():
            for step in range(num_steps):
                # Create timestep tensor with shape [B, L]
                t = torch.full((B, L), step * dt, device=current.device)
                velocity = self(current, t)
                current = current + velocity * dt
                
        return current

class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        
    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = x[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class SinusoidalPositionEmbedding(nn.Module):
    def __init__(self, dim, sequence_length):
        super().__init__()
        self.dim = dim
        self.sequence_length = sequence_length
        
    def forward(self, x):
        device = x.device
        positions = torch.arange(self.sequence_length, device=device)
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = positions[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        # Add batch dimension
        embeddings = embeddings.unsqueeze(0)  # Shape: [1, L, D]
        return embeddings.expand(x.shape[0], -1, -1)  # Shape: [B, L, D]

class SinusoidalTimeEmbedding(SinusoidalEmbedding):
    pass  # Just rename for clarity
