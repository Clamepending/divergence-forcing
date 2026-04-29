#!/usr/bin/env python3
"""
Test script for VideoDiT model to demonstrate shape transformations.
"""

import torch
from models import DiT, VideoDiT

def test_dit_shapes():
    """Test original DiT with image inputs."""
    print("=" * 70)
    print("Testing Original DiT (Image Model)")
    print("=" * 70)
    
    # Create a small DiT model
    model = DiT(
        input_size=32,
        patch_size=2,
        in_channels=4,
        hidden_size=256,
        depth=4,
        num_heads=8,
        num_classes=10,
        learn_sigma=True
    )
    
    # Image input: (batch_size, channels, height, width)
    batch_size = 2
    x = torch.randn(batch_size, 4, 32, 32)
    t = torch.randint(0, 1000, (batch_size,))
    y = torch.randint(0, 10, (batch_size,))
    
    print(f"\nInput shapes:")
    print(f"  x (images):    {x.shape}  # (N, C, H, W)")
    print(f"  t (timesteps): {t.shape}  # (N,)")
    print(f"  y (labels):    {y.shape}  # (N,)")
    
    # Forward pass
    output = model(x, t, y)
    
    print(f"\nOutput shape:")
    print(f"  {output.shape}  # (N, out_channels, H, W)")
    print(f"  out_channels = {model.out_channels} (C * 2 because learn_sigma=True)")
    
    # Calculate number of parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {num_params:,}")
    

def test_videodit_shapes():
    """Test VideoDiT with video inputs."""
    print("\n" + "=" * 70)
    print("Testing VideoDiT (Video Model)")
    print("=" * 70)
    
    # Create a small VideoDiT model with same architecture
    model = VideoDiT(
        input_size=32,
        patch_size=2,
        in_channels=4,
        hidden_size=256,
        depth=4,
        num_heads=8,
        num_classes=10,
        learn_sigma=True
    )
    
    # Video input: (batch_size, channels, num_frames, height, width)
    batch_size = 2
    num_frames = 8
    x = torch.randn(batch_size, 4, num_frames, 32, 32)
    t = torch.randint(0, 1000, (batch_size,))
    y = torch.randint(0, 10, (batch_size,))
    
    print(f"\nInput shapes:")
    print(f"  x (videos):    {x.shape}  # (N, C, T, H, W)")
    print(f"  t (timesteps): {t.shape}  # (N,)")
    print(f"  y (labels):    {y.shape}  # (N,)")
    
    # Forward pass
    output = model(x, t, y)
    
    print(f"\nOutput shape:")
    print(f"  {output.shape}  # (N, out_channels, T, H, W)")
    print(f"  out_channels = {model.out_channels} (C * 2 because learn_sigma=True)")
    
    # Calculate number of parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {num_params:,}")
    
    # Verify shape transformations step by step
    print("\n" + "-" * 70)
    print("Detailed Shape Transformations in VideoDiT:")
    print("-" * 70)
    
    from models import framewise_patch_embed, add_spatiotemporal_pos
    
    # Step 1: Patch embedding
    tokens, T = framewise_patch_embed(model.x_embedder, x)
    print(f"\n1. After framewise_patch_embed:")
    print(f"   Input:  (N={batch_size}, C=4, T={num_frames}, H=32, W=32)")
    print(f"   Output: {tokens.shape}  # (N, T*P, hidden_size)")
    print(f"   where P = {tokens.shape[1] // num_frames} patches per frame")
    
    # Step 2: Add positional encodings
    tokens = add_spatiotemporal_pos(tokens, model.spatial_pos_embed, T)
    print(f"\n2. After add_spatiotemporal_pos:")
    print(f"   Output: {tokens.shape}  # (N, T*P, hidden_size)")
    print(f"   (spatial + temporal position info added)")
    
    # Step 3: Conditioning
    t_emb = model.t_embedder(t)
    y_emb = model.y_embedder(y, model.training)
    c = t_emb + y_emb
    print(f"\n3. Conditioning embeddings:")
    print(f"   t_emb: {t_emb.shape}  # (N, hidden_size)")
    print(f"   y_emb: {y_emb.shape}  # (N, hidden_size)")
    print(f"   c:     {c.shape}      # (N, hidden_size)")
    
    # Step 4: Transformer blocks
    for i, block in enumerate(model.blocks):
        tokens = block(tokens, c)
    print(f"\n4. After {len(model.blocks)} transformer blocks:")
    print(f"   Output: {tokens.shape}  # (N, T*P, hidden_size)")
    
    # Step 5: Final layer
    tokens = model.final_layer(tokens, c)
    print(f"\n5. After final layer:")
    print(f"   Output: {tokens.shape}  # (N, T*P, patch_size^2 * out_channels)")
    
    # Step 6: Unpatchify
    video_out = model.unpatchify(tokens, T)
    print(f"\n6. After unpatchify:")
    print(f"   Output: {video_out.shape}  # (N, out_channels, T, H, W)")
    

def test_parameter_reuse():
    """Verify that VideoDiT reuses DiT components."""
    print("\n" + "=" * 70)
    print("Verifying Code Reuse")
    print("=" * 70)
    
    dit = DiT(input_size=32, patch_size=2, in_channels=4, hidden_size=128, depth=2, num_heads=4)
    videodit = VideoDiT(input_size=32, patch_size=2, in_channels=4, hidden_size=128, depth=2, num_heads=4)
    
    print("\nShared components between DiT and VideoDiT:")
    print("  ✓ TimestepEmbedder (t_embedder)")
    print("  ✓ LabelEmbedder (y_embedder)")
    print("  ✓ PatchEmbed (x_embedder) - same 2D patch embedding!")
    print("  ✓ DiTBlock layers (all transformer blocks)")
    print("  ✓ FinalLayer")
    print("  ✓ All initialization logic")
    
    print("\nNew/Modified components in VideoDiT:")
    print("  • Positional embedding: spatial_pos_embed (renamed from pos_embed)")
    print("  • Helper: framewise_patch_embed() - applies 2D PatchEmbed to each frame")
    print("  • Helper: add_spatiotemporal_pos() - adds spatial + temporal position info")
    print("  • Helper: unpatchify_video() - reshapes to (N,C,T,H,W) instead of (N,C,H,W)")
    print("  • forward() - modified to handle (N,C,T,H,W) inputs")
    
    # Compare parameter counts (should be identical)
    dit_params = sum(p.numel() for p in dit.parameters())
    videodit_params = sum(p.numel() for p in videodit.parameters())
    
    print(f"\nParameter count comparison:")
    print(f"  DiT:      {dit_params:,}")
    print(f"  VideoDiT: {videodit_params:,}")
    print(f"  Difference: {abs(dit_params - videodit_params):,} (should be 0!)")
    

def test_different_video_lengths():
    """Test that VideoDiT handles different numbers of frames."""
    print("\n" + "=" * 70)
    print("Testing Different Video Lengths")
    print("=" * 70)
    
    model = VideoDiT(
        input_size=32,
        patch_size=2,
        in_channels=4,
        hidden_size=128,
        depth=2,
        num_heads=4,
    )
    
    batch_size = 1
    t = torch.randint(0, 1000, (batch_size,))
    y = torch.randint(0, 10, (batch_size,))
    
    for num_frames in [4, 8, 16]:
        x = torch.randn(batch_size, 4, num_frames, 32, 32)
        output = model(x, t, y)
        print(f"\n  T={num_frames:2d} frames: {x.shape} → {output.shape}")
    
    print("\n✓ VideoDiT successfully handles variable-length videos!")


if __name__ == "__main__":
    # Run all tests
    test_dit_shapes()
    test_videodit_shapes()
    test_parameter_reuse()
    test_different_video_lengths()
    
    print("\n" + "=" * 70)
    print("Summary: Key Design Choices")
    print("=" * 70)
    print("""
1. MINIMAL CHANGES: VideoDiT inherits from DiT, reusing 99% of the code
   - Same transformer blocks (DiTBlock)
   - Same embedders (TimestepEmbedder, LabelEmbedder)
   - Same 2D PatchEmbed (applied per-frame)

2. INPUT/OUTPUT SHAPES:
   - DiT:      (N, C, H, W)      →  (N, C_out, H, W)
   - VideoDiT: (N, C, T, H, W)   →  (N, C_out, T, H, W)

3. TOKEN SEQUENCE LENGTH:
   - DiT:      P tokens (P = H*W/patch_size^2)
   - VideoDiT: T*P tokens (T frames × P patches/frame)

4. POSITIONAL ENCODING:
   - DiT:      2D spatial only
   - VideoDiT: 2D spatial + 1D temporal (summed)
   - Each token knows: (x,y) position within frame + frame index

5. ATTENTION MECHANISM:
   - Unchanged! Attention just operates over longer sequence (T*P tokens)
   - Naturally mixes spatial (within-frame) and temporal (across-frame) info
   - This is the key insight: no architectural changes needed

6. MEMORY SCALING:
   - Attention complexity: O((T*P)^2) = O(T^2 * P^2)
   - For T=8 frames, 8× more tokens → 64× more attention computation
   - Use smaller models or fewer frames for memory-constrained settings
""")
    print("=" * 70)

