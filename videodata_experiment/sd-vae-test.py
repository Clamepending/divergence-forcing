#!/usr/bin/env python3
"""
Simple test script for Stable Diffusion VAE (sd-vae-ft-mse)
Tests basic import and model loading
"""

import torch
import diffusers
from diffusers import AutoencoderKL
import matplotlib.pyplot as plt
import numpy as np

print("✓ PyTorch imported successfully")
print(f"  PyTorch version: {torch.__version__}")
print(f"  CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  CUDA version: {torch.version.cuda}")
    print(f"  Device count: {torch.cuda.device_count()}")

print(f"\n✓ Diffusers version: {diffusers.__version__}")
print("✓ Using AutoencoderKL (Stable Diffusion VAE)")

print("\n" + "="*60)
print("Loading Stable Diffusion VAE model (sd-vae-ft-mse)...")
print("(This will download ~300MB on first run)")
print("="*60 + "\n")

try:
    # Use standard 2D VAE from Stable Diffusion
    vae = AutoencoderKL.from_pretrained(
        "stabilityai/sd-vae-ft-mse",
        torch_dtype=torch.float32
    )
    
    print("✓ Model loaded successfully (2D image VAE)")
    
    # Print model info
    num_params = sum(p.numel() for p in vae.parameters())
    print(f"  Total parameters: {num_params:,}")
    
    vae.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vae = vae.to(device)
    print(f"  Model moved to: {device}")
    
    # Quick encoding test with small tensor
    print("\n" + "="*60)
    print("Testing encode/decode with 2D image tensor...")
    print("="*60 + "\n")
    
    # 2D image tensor (B, C, H, W)
    B, C, H, W = 1, 3, 256, 256
    x = torch.randn(B, C, H, W, device=device)
    print(f"Input shape (image): {x.shape}")
    
    with torch.no_grad():
        enc = vae.encode(x)
        z = enc.latent_dist.sample()
        print(f"Latent shape: {z.shape}")
        print(f"Compression: {x.numel() / z.numel():.2f}x")
        
        x_recon = vae.decode(z).sample
        print(f"Reconstructed shape: {x_recon.shape}")
    
    print("\n✓ All tests passed!")
    
    # Visualize input noise and decoded image
    print("\n" + "="*60)
    print("Creating visualization...")
    print("="*60 + "\n")
    
    # Move tensors to CPU and convert to numpy
    x_np = x[0].cpu().numpy()  # Shape: (C, H, W)
    x_recon_np = x_recon[0].cpu().numpy()  # Shape: (C, H, W)
    
    # Transpose to (H, W, C) for matplotlib
    x_np = np.transpose(x_np, (1, 2, 0))
    x_recon_np = np.transpose(x_recon_np, (1, 2, 0))
    
    # Normalize to [0, 1] for display
    # Input is random noise, so we'll use min-max normalization
    x_np = (x_np - x_np.min()) / (x_np.max() - x_np.min())
    x_recon_np = (x_recon_np - x_recon_np.min()) / (x_recon_np.max() - x_recon_np.min())
    
    # Create figure with subplots
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot input noise
    axes[0].imshow(x_np)
    axes[0].set_title('Input Random Noise\n(Normalized)', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    # Plot decoded image
    axes[1].imshow(x_recon_np)
    axes[1].set_title('VAE Decoded Output\n(Reconstructed)', fontsize=14, fontweight='bold')
    axes[1].axis('off')
    
    plt.suptitle(f'Stable Diffusion VAE (sd-vae-ft-mse)\nInput: {x.shape} → Latent: {z.shape} → Output: {x_recon.shape}',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    # Save the figure
    output_path = 'vae_visualization.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Visualization saved to: {output_path}")
    
    # Show the plot
    plt.show()
    print("✓ Visualization displayed!")
    
except Exception as e:
    print(f"\n✗ Error: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

