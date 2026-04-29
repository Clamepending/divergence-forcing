# VideoDiT Implementation: Converting DiT to Video Diffusion

This document explains the `VideoDiT` implementation - a video diffusion model that extends the image-based `DiT` (Diffusion Transformer) with minimal code changes.

## Overview

The `VideoDiT` class converts a 2D image diffusion model into a video diffusion model by:
1. **Reusing the entire DiT architecture** (transformer blocks, embedders, etc.)
2. **Changing only the I/O handling** to support temporal dimension
3. **Adding temporal positional encodings** to complement spatial encodings

## Key Design Philosophy

**Maximum Code Reuse**: VideoDiT inherits from DiT and reuses ~99% of the code. The same transformer blocks that process spatial patches now process spatiotemporal patches.

## Input/Output Shape Changes

```python
# Original DiT (Image Model)
Input:  (N, C, H, W)          # N images
Output: (N, C_out, H, W)      # Predicted noise/velocity

# VideoDiT (Video Model)  
Input:  (N, C, T, H, W)       # N videos with T frames each
Output: (N, C_out, T, H, W)   # Predicted noise/velocity per frame
```

Where:
- `N` = batch size
- `C` = channels (e.g., 4 for VAE latents)
- `T` = number of frames
- `H, W` = spatial dimensions

## Detailed Implementation

### 1. Framewise Patch Embedding

**Function**: `framewise_patch_embed(patch_embed, x)`

**Purpose**: Apply the existing 2D PatchEmbed to each frame independently.

**Shape Transformations**:
```python
Input:  (N, C, T, H, W)           # Video
Step 1: (N, T, C, H, W)           # Permute - time first
Step 2: (N*T, C, H, W)            # Merge batch & time
Step 3: (N*T, P, D)               # Apply 2D PatchEmbed, P patches per frame
Step 4: (N, T, P, D)              # Reshape back
Step 5: (N, T*P, D)               # Flatten to sequence
```

**Key Insight**: Treat each frame as a separate image, then concatenate all patches into one long sequence. This allows 100% reuse of the 2D PatchEmbed module.

### 2. Temporal Positional Encoding

**Function**: `get_1d_sincos_time_embed(embed_dim, T)`

**Purpose**: Create unique embeddings for each frame index.

**Implementation**:
```python
# Create frequencies (same as spatial PE)
omega = 1.0 / (10000 ** (np.arange(D/2) / (D/2)))

# Apply to frame indices [0, 1, 2, ..., T-1]
t = np.arange(T)[:, None]  # (T, 1)
out = t @ omega[None, :]    # (T, D/2)

# Sinusoidal encoding
emb = [sin(out), cos(out)]  # (T, D)
```

**Output**: `(T, D)` - one unique embedding per frame

### 3. Spatiotemporal Positional Encoding

**Function**: `add_spatiotemporal_pos(x, spatial_pe, T)`

**Purpose**: Combine spatial (within-frame) and temporal (across-frame) position information.

**Shape Logic**:
```python
Input tokens:        (N, T*P, D)    # T frames × P patches per frame
Spatial PE:          (1, P, D)      # Position within one frame

# Extend spatial PE for all frames
Spatial (repeated):  (1, T*P, D)    # Same spatial pattern × T times
                                    # [patch_pos_0...P] repeated T times

# Create temporal PE for all patches  
Temporal:            (T, D)         # One per frame
Temporal (repeated): (1, T*P, D)    # Each frame's PE repeated P times
                                    # [frame_0]*P + [frame_1]*P + ... + [frame_T-1]*P

# Sum all three
Output: x + spatial + temporal      # (N, T*P, D)
```

**Each token now knows**:
- Its **(x, y) position within the frame** (spatial PE)
- **Which frame it belongs to** (temporal PE)

### 4. Unpatchify for Video

**Function**: `unpatchify_video(x, T, patch_size, out_channels)`

**Purpose**: Convert patch sequence back to video format.

**Shape Transformations**:
```python
Input:  (N, T*P, patch_size² * C)         # Sequence of patch predictions
Step 1: (N, T, h, w, p, p, C)             # Reshape (h×w = P)
Step 2: (N, C, T, h, p, w, p)             # Permute
Step 3: (N, C, T, h*p, w*p)               # Merge patches → (N, C, T, H, W)
```

This is the inverse of patchify, adapted for the temporal dimension.

### 5. The VideoDiT Class

```python
class VideoDiT(DiT):
    def __init__(self, ...):
        # Initialize parent DiT (all transformer blocks, embedders, etc.)
        super().__init__(...)
        
        # Rename pos_embed → spatial_pos_embed for clarity
        self.spatial_pos_embed = self.pos_embed
        delattr(self, 'pos_embed')
    
    def forward(self, x, t, y):
        # x: (N, C, T, H, W)
        
        # 1. Framewise patch embedding
        tokens, T = framewise_patch_embed(self.x_embedder, x)  # (N, T*P, D)
        
        # 2. Add spatial + temporal position encodings
        tokens = add_spatiotemporal_pos(tokens, self.spatial_pos_embed, T)
        
        # 3. Conditioning (unchanged from DiT)
        t_emb = self.t_embedder(t)           # (N, D)
        y_emb = self.y_embedder(y, ...)      # (N, D)
        c = t_emb + y_emb                    # (N, D)
        
        # 4. Transformer blocks (unchanged!)
        for block in self.blocks:
            tokens = block(tokens, c)        # (N, T*P, D)
        
        # 5. Final layer (unchanged!)
        tokens = self.final_layer(tokens, c) # (N, T*P, p²*C_out)
        
        # 6. Unpatchify to video
        return self.unpatchify(tokens, T)    # (N, C_out, T, H, W)
```

## What's Reused from DiT (No Changes)

✅ **All transformer blocks** (`DiTBlock`)
- Self-attention with adaptive layer norm
- MLP with GELU activation
- AdaLN modulation

✅ **All embedders**
- `TimestepEmbedder` - for diffusion timestep
- `LabelEmbedder` - for class conditioning
- `PatchEmbed` - for converting patches to tokens

✅ **Final layer** (`FinalLayer`)
- Per-token prediction with AdaLN

✅ **All initialization logic**
- Xavier uniform for linear layers
- Zero-out for modulation layers
- Pretrained-style initialization

## What's New/Modified in VideoDiT

🆕 **Helper Functions**:
1. `framewise_patch_embed()` - apply 2D PatchEmbed per frame
2. `get_1d_sincos_time_embed()` - temporal positional encoding
3. `add_spatiotemporal_pos()` - combine spatial + temporal PE
4. `unpatchify_video()` - reshape to (N,C,T,H,W)

🔄 **Modified Components**:
1. `__init__()` - rename `pos_embed` → `spatial_pos_embed`
2. `forward()` - handle (N,C,T,H,W) instead of (N,C,H,W)
3. `forward_with_cfg()` - classifier-free guidance for videos

## Token Sequence Length

The key difference in memory/compute:

```python
# DiT (Image)
Sequence length = P = (H/patch_size) × (W/patch_size)
Example: 32×32 image, patch_size=2 → P = 16×16 = 256 tokens

# VideoDiT (Video)
Sequence length = T × P
Example: 8 frames, 32×32, patch_size=2 → 8 × 256 = 2048 tokens
```

**Attention Complexity**:
- DiT: O(P²) = O(256²) = 65K operations
- VideoDiT: O((T×P)²) = O(2048²) = 4M operations

For T=8 frames: **64× more attention computation** (8² = 64)

## How Attention Mixes Space and Time

The beautiful part: **no architectural changes needed!**

The transformer's self-attention mechanism operates on a sequence of tokens. It doesn't "know" whether tokens represent:
- Patches in an image (DiT)
- Patches across video frames (VideoDiT)

By creating a sequence `[frame0_patches, frame1_patches, ..., frameT_patches]`, attention naturally learns to:
- Mix information **within frames** (spatial relationships)
- Mix information **across frames** (temporal relationships)

The positional encodings tell each token where it is in space and time, allowing the model to learn meaningful spatiotemporal patterns.

## Memory Considerations

**Token count grows linearly with frames**: `T*P` tokens

**Attention memory grows quadratically**: O((T×P)²)

**Strategies for large videos**:
1. **Fewer frames**: Use T=4 or T=8 instead of T=16
2. **Smaller spatial resolution**: 32×32 instead of 64×64
3. **Larger patch size**: 4×4 instead of 2×2 patches
4. **Smaller model**: Reduce hidden_size and depth
5. **Local attention patterns**: (not implemented here, but possible)

## Usage Example

```python
from models import VideoDiT

# Create model
model = VideoDiT(
    input_size=32,        # Spatial size (H=W=32)
    patch_size=2,         # 2×2 patches
    in_channels=4,        # VAE latent channels
    hidden_size=512,
    depth=12,             # 12 transformer layers
    num_heads=8,
    num_classes=101,      # UCF-101 has 101 classes
    learn_sigma=True      # Predict both mean and variance
)

# Forward pass
batch_size = 2
num_frames = 8
x = torch.randn(batch_size, 4, num_frames, 32, 32)  # Video latents
t = torch.randint(0, 1000, (batch_size,))            # Diffusion timestep
y = torch.randint(0, 101, (batch_size,))             # Class label

output = model(x, t, y)  # (2, 8, 8, 32, 32) - 8 output channels (4*2 for sigma)
```

## Training (No Changes from DiT)

The training loop is identical to DiT:

1. **Sample noise level** t ~ Uniform(0, 1000)
2. **Add noise to video**: x_t = √(α_t) · x_0 + √(1-α_t) · ε
3. **Predict noise**: ε_pred = model(x_t, t, class)
4. **Loss**: MSE(ε_pred, ε)

The model learns to denoise videos frame-by-frame while maintaining temporal coherence through the shared attention mechanism.

## Comparison: DiT vs VideoDiT

| Aspect | DiT | VideoDiT |
|--------|-----|----------|
| **Input Shape** | (N, C, H, W) | (N, C, T, H, W) |
| **Output Shape** | (N, C_out, H, W) | (N, C_out, T, H, W) |
| **Token Count** | P | T × P |
| **Positional Encoding** | 2D spatial | 2D spatial + 1D temporal |
| **Patch Embedding** | Single 2D op | Per-frame 2D op |
| **Transformer Blocks** | Same | Same (reused!) |
| **Attention Scope** | Spatial only | Spatial + Temporal |
| **Parameter Count** | Same | Same (identical!) |

## Why This Design Works

1. **Simplicity**: Minimal code changes, maximum reuse
2. **Effectiveness**: Attention naturally learns spatiotemporal patterns
3. **Flexibility**: Works with any number of frames (variable T)
4. **Compatibility**: Can initialize from pretrained DiT weights
5. **Extensibility**: Easy to add 3D convs, temporal blocks, etc. later

## Limitations & Future Work

**Current limitations**:
- Quadratic memory scaling with T (attention is O((T×P)²))
- No explicit temporal bias (all tokens treated equally)
- Global attention may be overkill for local motion

**Possible improvements**:
- Factorized space-time attention (separate spatial & temporal)
- Sliding window attention for very long videos
- Temporal downsampling (low fps for distant frames)
- Hybrid conv-transformer for temporal dimension

## Conclusion

VideoDiT demonstrates that **video diffusion models don't require complex architectures**. By:
1. Treating frames as a longer sequence of patches
2. Adding temporal positional encodings
3. Letting attention mix space and time naturally

We get a working video diffusion model with minimal changes to a proven image diffusion architecture (DiT).

The key insight: **The transformer doesn't care what the tokens represent.** Give it spatiotemporal information through positioning, and it will learn spatiotemporal patterns.

