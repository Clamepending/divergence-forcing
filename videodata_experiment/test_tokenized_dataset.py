#!/usr/bin/env python3
"""
Test script for TokenizedVideoDataset.
Loads pre-tokenized latents and decodes them to verify the pipeline is working.
"""

import torch
from diffusers import AutoencoderKL
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from tokenized_dataset import TokenizedVideoDataset

def decode_latents(vae, latents, device):
    """
    Decode latents back to images.
    
    Args:
        vae: AutoencoderKL model
        latents: tensor of shape (T, C, H, W) or (B, T, C, H, W)
        device: torch device
    
    Returns:
        decoded images as numpy array (T, H, W, 3) in [0, 1] range
    """
    # Handle both (T, C, H, W) and (B, T, C, H, W)
    if latents.ndim == 5:
        latents = latents[0]  # Take first batch item
    
    T, C, H, W = latents.shape
    latents = latents.to(device)
    
    decoded_frames = []
    
    with torch.no_grad():
        # Decode frame by frame
        for i in range(T):
            z = latents[i:i+1]  # (1, C, H, W)
            
            # Decode
            img = vae.decode(z).sample  # (1, 3, H_out, W_out)
            
            # Convert to numpy and normalize to [0, 1]
            img = img[0].cpu().numpy()  # (3, H_out, W_out)
            img = np.transpose(img, (1, 2, 0))  # (H_out, W_out, 3)
            
            # Normalize from [-1, 1] to [0, 1]
            img = (img + 1.0) / 2.0
            img = np.clip(img, 0, 1)
            
            decoded_frames.append(img)
    
    return np.array(decoded_frames)  # (T, H, W, 3)


def visualize_video_frames(frames, title="Video Frames", save_path="decoded_video.png"):
    """
    Create a grid visualization of all frames.
    
    Args:
        frames: numpy array of shape (T, H, W, 3)
        title: title for the figure
        save_path: where to save the visualization
    """
    T = len(frames)
    
    # Determine grid size (try to make it roughly square)
    cols = int(np.ceil(np.sqrt(T)))
    rows = int(np.ceil(T / cols))
    
    # Create figure
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    
    # Flatten axes for easier indexing
    if rows == 1 and cols == 1:
        axes = np.array([axes])
    axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]
    
    # Plot each frame
    for i in range(T):
        axes[i].imshow(frames[i])
        axes[i].set_title(f'Frame {i}', fontsize=10)
        axes[i].axis('off')
    
    # Hide unused subplots
    for i in range(T, len(axes)):
        axes[i].axis('off')
    
    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    # Save figure
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Visualization saved to: {save_path}")
    
    return fig


def main():
    print("="*60)
    print("Testing TokenizedVideoDataset + VAE Decoder")
    print("="*60 + "\n")
    
    # Setup paths
    tokenized_dir = Path("UCF101_simple_tokenized")
    
    if not tokenized_dir.exists():
        print(f"✗ Error: Tokenized dataset not found at {tokenized_dir}")
        print("Please run tokenize_ucf101.py first to create the tokenized dataset")
        return
    
    # Load VAE model
    print("Loading Stable Diffusion VAE decoder...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    vae = AutoencoderKL.from_pretrained(
        "stabilityai/sd-vae-ft-mse",
        torch_dtype=torch.float32
    )
    vae.eval()
    vae = vae.to(device)
    print("✓ VAE model loaded\n")
    
    # Create dataset (no train/val split for testing)
    print("Loading TokenizedVideoDataset...")
    dataset = TokenizedVideoDataset(
        tokenized_dir=str(tokenized_dir),
        max_frames=None  # Load all frames
    )
    
    print(f"✓ Dataset loaded")
    print(f"  Total videos: {len(dataset)}")
    print(f"  Number of classes: {dataset.num_classes}")
    print(f"  Class names: {dataset.class_names[:5]}...\n")
    
    # Sample a video
    print("Sampling video from dataset...")
    sample_idx = 0
    sample = dataset[sample_idx]
    
    print(f"✓ Loaded sample video:")
    print(f"  Video name: {sample['video_name']}")
    print(f"  Class: {sample['class_name']} (idx: {sample['class_idx']})")
    print(f"  Number of frames: {sample['num_frames']}")
    print(f"  Latents shape: {sample['latents'].shape}")
    print(f"  Latents dtype: {sample['latents'].dtype}")
    print(f"  Latents range: [{sample['latents'].min():.3f}, {sample['latents'].max():.3f}]")
    print()
    
    # Decode latents
    print("Decoding latents back to images...")
    decoded_frames = decode_latents(vae, sample['latents'], device)
    print(f"✓ Decoded {len(decoded_frames)} frames")
    print(f"  Decoded shape: {decoded_frames.shape}")
    print(f"  Decoded range: [{decoded_frames.min():.3f}, {decoded_frames.max():.3f}]")
    print()
    
    # Create visualization
    print("Creating visualization...")
    title = f"{sample['class_name']} - {sample['video_name']}\n{sample['num_frames']} frames"
    save_path = f"decoded_video_{sample['class_name']}_{sample_idx}.png"
    
    fig = visualize_video_frames(decoded_frames, title=title, save_path=save_path)
    
    print()
    print("="*60)
    print("Test completed successfully! ✓")
    print("="*60)
    print(f"\nYou can now:")
    print(f"1. View the decoded video frames in: {save_path}")
    print(f"2. Load the dataset in your training script")
    print(f"3. Use collate_fn_pad or collate_fn_uniform for batching")


if __name__ == "__main__":
    main()

