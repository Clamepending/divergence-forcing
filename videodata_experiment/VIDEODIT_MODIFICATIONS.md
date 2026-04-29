# VideoDiT: Exact Modifications Summary

This document shows the **exact modifications** made to convert DiT (image) to VideoDiT (video).

## Files Modified

- ✏️ `models.py` - Added helper functions and VideoDiT class
- 📄 `VIDEODIT_EXPLANATION.md` - Detailed implementation guide (created)
- 🧪 `test_videodit.py` - Test script (created)

## Shape Transformation Overview

```python
# DiT (Image Model)
forward(x, t, y):
    x: (N, C, H, W) → (N, C, H, W)

# VideoDiT (Video Model)  
forward(x, t, y):
    x: (N, C, T, H, W) → (N, C, T, H, W)
```

## Code Additions to `models.py`

### 1. Helper Function: Framewise Patch Embedding

```python
def framewise_patch_embed(patch_embed, x):
    """Apply 2D patch embedding to each frame independently."""
    N, C, T, H, W = x.shape
    x = x.permute(0, 2, 1, 3, 4)        # (N, T, C, H, W)
    x = x.reshape(N*T, C, H, W)         # Merge batch & time
    tokens = patch_embed(x)             # (N*T, P, D)
    tokens = tokens.view(N, T, -1, tokens.shape[-1])  # (N, T, P, D)
    tokens = tokens.reshape(N, T * tokens.shape[2], tokens.shape[3])  # (N, T*P, D)
    return tokens, T
```

**Purpose**: Reuse the existing 2D PatchEmbed on each frame, then concatenate.

**Key insight**: Treat each frame as a separate image by merging batch and time dimensions.

### 2. Helper Function: Temporal Positional Encoding

```python
def get_1d_sincos_time_embed(embed_dim, T):
    """Create 1D sinusoidal temporal positional embeddings."""
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega = 1.0 / (10000 ** (omega / (embed_dim // 2)))
    t = np.arange(T, dtype=np.float64)[:, None]  # (T, 1)
    out = t @ omega[None, :]                     # (T, D/2)
    emb = np.concatenate([np.sin(out), np.cos(out)], axis=1)  # (T, D)
    return emb
```

**Purpose**: Generate unique embeddings for each frame index (0, 1, 2, ..., T-1).

**Design choice**: Same sinusoidal pattern as spatial PE, but for temporal dimension.

### 3. Helper Function: Spatiotemporal Positional Encoding

```python
def add_spatiotemporal_pos(x, spatial_pe, T):
    """Add spatial and temporal positional encodings."""
    N, L, D = x.shape
    P = spatial_pe.shape[1]  # Patches per frame
    
    # Spatial PE: repeat for all frames
    spatial = spatial_pe.repeat(1, T, 1)  # (1, T*P, D)
    
    # Temporal PE: repeat for all patches in each frame
    time_pe = torch.from_numpy(get_1d_sincos_time_embed(D, T)).float().to(x.device)
    time_pe = time_pe[:, None, :].repeat(1, P, 1).reshape(1, T*P, D)  # (1, T*P, D)
    
    return x + spatial + time_pe
```

**Purpose**: Each token gets both spatial (within-frame position) and temporal (frame index) info.

**Shape logic**:
- Spatial: `(1, P, D)` → `(1, T*P, D)` - same pattern repeated T times
- Temporal: `(T, D)` → `(1, T*P, D)` - each frame's PE repeated P times

### 4. Helper Function: Video Unpatchify

```python
def unpatchify_video(x, T, patch_size, out_channels):
    """Convert patch sequence back to video format."""
    N, L, D = x.shape
    p = patch_size
    c = out_channels
    P = L // T
    h = w = int(P ** 0.5)
    
    x = x.view(N, T, h, w, p, p, c)            # (N, T, h, w, p, p, C)
    x = x.permute(0, 6, 1, 2, 4, 3, 5)         # (N, C, T, h, p, w, p)
    x = x.reshape(N, c, T, h*p, w*p)           # (N, C, T, H, W)
    return x
```

**Purpose**: Reverse of patchify - reshape tokens back to video.

**Key difference from DiT**: Output is `(N, C, T, H, W)` instead of `(N, C, H, W)`.

### 5. New Class: VideoDiT

```python
class VideoDiT(DiT):
    """Video Diffusion Transformer - extends DiT to handle videos."""
    
    def __init__(self, input_size=32, patch_size=2, in_channels=4, 
                 hidden_size=1152, depth=28, num_heads=16, mlp_ratio=4.0,
                 class_dropout_prob=0.1, num_classes=1000, learn_sigma=True):
        # Initialize parent DiT (reuses everything!)
        super().__init__(input_size, patch_size, in_channels, hidden_size,
                         depth, num_heads, mlp_ratio, class_dropout_prob,
                         num_classes, learn_sigma)
        
        # Rename pos_embed → spatial_pos_embed for clarity
        self.spatial_pos_embed = self.pos_embed
        delattr(self, 'pos_embed')
    
    def unpatchify(self, x, T):
        """Override to handle video format."""
        return unpatchify_video(x, T, self.patch_size, self.out_channels)
    
    def forward(self, x, t, y):
        """
        Forward pass for videos.
        x: (N, C, T, H, W) - video input
        t: (N,) - diffusion timesteps  
        y: (N,) - class labels
        Returns: (N, out_channels, T, H, W)
        """
        # Step 1: Framewise patch embedding
        tokens, T_frames = framewise_patch_embed(self.x_embedder, x)  # (N, T*P, D)
        
        # Step 2: Add spatial + temporal positional encodings
        tokens = add_spatiotemporal_pos(tokens, self.spatial_pos_embed, T_frames)
        
        # Step 3: Conditioning (unchanged from DiT)
        t_emb = self.t_embedder(t)
        y_emb = self.y_embedder(y, self.training)
        c = t_emb + y_emb
        
        # Step 4: Transformer blocks (unchanged!)
        for block in self.blocks:
            tokens = block(tokens, c)
        
        # Step 5: Final layer (unchanged!)
        tokens = self.final_layer(tokens, c)
        
        # Step 6: Unpatchify to video
        return self.unpatchify(tokens, T_frames)
    
    def forward_with_cfg(self, x, t, y, cfg_scale):
        """Classifier-free guidance for videos."""
        half = x[: len(x) // 2]
        combined = torch.cat([half, half], dim=0)
        model_out = self.forward(combined, t, y)
        
        eps, rest = model_out[:, :3], model_out[:, 3:]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        eps = torch.cat([half_eps, half_eps], dim=0)
        return torch.cat([eps, rest], dim=1)
```

## What's Reused (No Changes)

The following components are **100% reused** from DiT:

| Component | Purpose | Reused? |
|-----------|---------|---------|
| `TimestepEmbedder` | Embed diffusion timestep | ✅ Yes |
| `LabelEmbedder` | Embed class labels with CFG | ✅ Yes |
| `PatchEmbed` | Convert patches to tokens | ✅ Yes |
| `DiTBlock` | Transformer block with AdaLN | ✅ Yes |
| `FinalLayer` | Output layer with AdaLN | ✅ Yes |
| `initialize_weights()` | Weight initialization | ✅ Yes |
| All sinusoidal PE functions | Position encoding utilities | ✅ Yes |

**Total parameters**: Identical between DiT and VideoDiT!

## Shape Flow Comparison

### DiT (Image)
```
Input:         (N, C, H, W)
PatchEmbed:    (N, P, D)              where P = H*W/patch_size²
+ Pos Embed:   (N, P, D)
Transformer:   (N, P, D)
Final Layer:   (N, P, patch_size²*C_out)
Unpatchify:    (N, C_out, H, W)
```

### VideoDiT (Video)
```
Input:         (N, C, T, H, W)
PatchEmbed:    (N, T*P, D)            where P = H*W/patch_size²
+ Pos Embed:   (N, T*P, D)            spatial + temporal
Transformer:   (N, T*P, D)
Final Layer:   (N, T*P, patch_size²*C_out)
Unpatchify:    (N, C_out, T, H, W)
```

**Key difference**: Sequence length is `P` vs `T*P` tokens.

## Design Rationale for Each Modification

### Why framewise patch embedding?
- ✅ **Reuses existing 2D PatchEmbed** without any modifications
- ✅ Simple to implement (just reshape + apply + reshape back)
- ✅ Each frame gets consistent spatial tokenization
- ❌ Alternative (3D convolution) would require new code & parameters

### Why separate spatial + temporal PE?
- ✅ **Reuses existing 2D spatial PE** from parent DiT class
- ✅ Temporal PE follows same sinusoidal pattern (consistency)
- ✅ Additive combination is simple and effective
- ✅ Each token knows: where in frame (spatial) + which frame (temporal)
- ❌ Alternative (learned PE) would require training from scratch

### Why global attention across all T*P tokens?
- ✅ **No changes to transformer blocks** - 100% reuse
- ✅ Attention naturally learns spatial + temporal patterns
- ✅ No architectural decisions about space-time factorization
- ❌ Memory scales as O((T*P)²) - quadratic in sequence length
- ❌ May be overkill for local motion patterns

### Why inherit from DiT?
- ✅ **Maximum code reuse** (~99% of code is unchanged)
- ✅ Can load pretrained DiT weights (spatial components)
- ✅ All initialization logic is inherited
- ✅ Easy to maintain (changes to DiT propagate to VideoDiT)

## Memory and Compute Scaling

| Property | DiT | VideoDiT | Scaling Factor |
|----------|-----|----------|----------------|
| Sequence Length | P | T×P | ×T |
| Attention FLOPs | O(P²) | O((T×P)²) | ×T² |
| Attention Memory | O(P²) | O((T×P)²) | ×T² |
| Model Parameters | N | N | ×1 (same!) |

**Example** (32×32 image, patch_size=2, T=8 frames):
- DiT: 256 tokens → 65K attention ops
- VideoDiT: 2048 tokens → 4.2M attention ops (64× more)

## Usage Comparison

### DiT Usage
```python
from models import DiT

model = DiT(input_size=32, patch_size=2, in_channels=4,
            hidden_size=512, depth=12, num_heads=8)

x = torch.randn(2, 4, 32, 32)      # Images
t = torch.randint(0, 1000, (2,))    # Timesteps
y = torch.randint(0, 100, (2,))     # Labels

out = model(x, t, y)  # (2, 8, 32, 32) if learn_sigma=True
```

### VideoDiT Usage
```python
from models import VideoDiT

model = VideoDiT(input_size=32, patch_size=2, in_channels=4,
                 hidden_size=512, depth=12, num_heads=8)

x = torch.randn(2, 4, 8, 32, 32)   # Videos (8 frames)
t = torch.randint(0, 1000, (2,))   # Timesteps
y = torch.randint(0, 100, (2,))    # Labels

out = model(x, t, y)  # (2, 8, 8, 32, 32) if learn_sigma=True
```

**Only difference**: Add `T` dimension to input and output!

## Training Compatibility

**Good news**: Training code is identical!

```python
# Same training loop for both DiT and VideoDiT
for batch in dataloader:
    videos, labels = batch  # (N, C, T, H, W) for VideoDiT
                            # (N, C, H, W) for DiT
    
    # Sample noise level
    t = torch.randint(0, 1000, (N,))
    
    # Add noise
    noise = torch.randn_like(videos)
    noisy_videos = sqrt_alpha[t] * videos + sqrt_one_minus_alpha[t] * noise
    
    # Predict noise
    pred_noise = model(noisy_videos, t, labels)
    
    # MSE loss
    loss = F.mse_loss(pred_noise, noise)
    loss.backward()
```

No changes to training logic - just different input shapes!

## Summary of Modifications

### Lines Added
- ~180 lines total:
  - ~80 lines: 4 helper functions with docstrings
  - ~100 lines: VideoDiT class with docstrings

### Lines Modified
- 0 lines in DiT class (100% unchanged!)

### Lines Removed
- 0 lines

### Code Reuse Percentage
- **~99%** of DiT code is reused unchanged
- Only added new functions and a thin wrapper class

### Complexity Assessment
- Helper functions: Simple reshape operations
- VideoDiT class: Mostly calls to helpers and parent methods
- No complex architectural changes
- No new learnable components (same parameters as DiT)

## Testing Checklist

To verify VideoDiT works correctly:

- [ ] Import works: `from models import VideoDiT`
- [ ] Instantiation works: `model = VideoDiT(...)`
- [ ] Forward pass works: `out = model(x, t, y)` where `x.shape = (N,C,T,H,W)`
- [ ] Output shape correct: `out.shape = (N, out_channels, T, H, W)`
- [ ] Parameter count matches DiT: `sum(p.numel() for p in model.parameters())`
- [ ] Variable frame count works: Test with T=4, T=8, T=16
- [ ] Gradient flows: `loss.backward()` works
- [ ] CFG works: `model.forward_with_cfg(x, t, y, cfg_scale=3.0)`

## Conclusion

VideoDiT achieves video diffusion with **minimal code changes**:

1. ✅ **4 helper functions** (~80 lines) for video-specific operations
2. ✅ **1 wrapper class** (~100 lines) that orchestrates helpers
3. ✅ **100% reuse** of transformer architecture
4. ✅ **Same parameter count** as DiT
5. ✅ **Same training procedure** as DiT

The key insight: **Transformers don't care what tokens represent.** By creating a sequence of spatiotemporal tokens and providing position information, the standard attention mechanism naturally learns to mix spatial and temporal patterns.

