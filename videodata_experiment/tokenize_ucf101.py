#!/usr/bin/env python3
"""
Tokenize UCF101_simple videos using Stable Diffusion VAE.
Saves encoded latents in a simple format for PyTorch training.

Output structure:
UCF101_simple_tokenized/
├── latents/
│   ├── ApplyEyeMakeup/
│   │   ├── v_ApplyEyeMakeup_g01_c01.pt
│   │   └── ...
│   └── ...
├── metadata.json  # Dataset statistics and info
└── class_labels.txt  # Class names and indices
"""

import torch
from diffusers import AutoencoderKL
import cv2
import numpy as np
from pathlib import Path
import json
from tqdm import tqdm
import argparse


def load_vae(device="cuda"):
    """Load the Stable Diffusion VAE model."""
    print("Loading VAE model...")
    vae = AutoencoderKL.from_pretrained(
        "stabilityai/sd-vae-ft-mse",
        torch_dtype=torch.float32
    )
    vae.eval()
    vae = vae.to(device)
    print(f"✓ VAE loaded on {device}")
    return vae


def load_video_frames(video_path, max_frames=None):
    """
    Load video frames from file.
    
    Args:
        video_path: Path to video file
        max_frames: Maximum number of frames to load (None = all)
    
    Returns:
        numpy array of shape (T, H, W, C) with values in [0, 255]
    """
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # Convert BGR to RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
        
        if max_frames and len(frames) >= max_frames:
            break
    
    cap.release()
    
    if len(frames) == 0:
        return None
    
    return np.stack(frames, axis=0)  # Shape: (T, H, W, C)


def preprocess_frames(frames):
    """
    Preprocess frames for VAE encoding.
    
    Args:
        frames: numpy array (T, H, W, C) with values in [0, 255]
    
    Returns:
        torch tensor (T, C, H, W) with values in [-1, 1]
    """
    # Convert to float and normalize to [0, 1]
    frames = frames.astype(np.float32) / 255.0
    
    # Normalize to [-1, 1] (VAE expects this range)
    frames = frames * 2.0 - 1.0
    
    # Transpose to (T, C, H, W)
    frames = np.transpose(frames, (0, 3, 1, 2))
    
    # Convert to torch tensor
    frames = torch.from_numpy(frames)
    
    return frames


def encode_video(vae, frames, device="cuda", batch_size=8):
    """
    Encode video frames to latent space.
    
    Args:
        vae: VAE model
        frames: torch tensor (T, C, H, W)
        device: device to use
        batch_size: number of frames to encode at once
    
    Returns:
        torch tensor of latents (T, latent_C, latent_H, latent_W)
    """
    frames = frames.to(device)
    T = frames.shape[0]
    latents = []
    
    with torch.no_grad():
        for i in range(0, T, batch_size):
            batch = frames[i:i+batch_size]
            enc = vae.encode(batch)
            z = enc.latent_dist.sample()
            latents.append(z.cpu())
    
    # Concatenate all latents
    latents = torch.cat(latents, dim=0)
    
    return latents


def process_dataset(input_dir, output_dir, device="cuda", max_frames=None, batch_size=8):
    """
    Process entire UCF101_simple dataset.
    
    Args:
        input_dir: Path to UCF101_simple directory
        output_dir: Path to output directory (UCF101_simple_tokenized)
        device: Device to use for encoding
        max_frames: Maximum frames per video (None = all)
        batch_size: Batch size for encoding
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    latents_path = output_path / "latents"
    
    # Create output directories
    output_path.mkdir(exist_ok=True)
    latents_path.mkdir(exist_ok=True)
    
    # Load VAE
    vae = load_vae(device)
    
    # Get all video files and class names
    video_files = sorted(list(input_path.glob("*/*.avi")))
    class_names = sorted(list(set([v.parent.name for v in video_files])))
    
    print(f"\nFound {len(video_files)} videos across {len(class_names)} classes")
    print(f"Output directory: {output_path}")
    
    # Create class directories
    for class_name in class_names:
        (latents_path / class_name).mkdir(exist_ok=True)
    
    # Save class labels
    with open(output_path / "class_labels.txt", "w") as f:
        for idx, class_name in enumerate(class_names):
            f.write(f"{idx}\t{class_name}\n")
    
    print(f"✓ Created {len(class_names)} class directories")
    
    # Process videos
    metadata = {
        "num_videos": len(video_files),
        "num_classes": len(class_names),
        "class_names": class_names,
        "max_frames": max_frames,
        "vae_model": "stabilityai/sd-vae-ft-mse",
        "videos": {}
    }
    
    successful = 0
    failed = 0
    
    print("\nProcessing videos...")
    for video_path in tqdm(video_files, desc="Encoding videos"):
        try:
            # Load video frames
            frames = load_video_frames(video_path, max_frames=max_frames)
            
            if frames is None or len(frames) == 0:
                print(f"\n⚠ Skipping {video_path.name}: No frames loaded")
                failed += 1
                continue
            
            # Preprocess
            frames_tensor = preprocess_frames(frames)
            
            # Encode to latent space
            latents = encode_video(vae, frames_tensor, device=device, batch_size=batch_size)
            
            # Save latents
            class_name = video_path.parent.name
            output_file = latents_path / class_name / f"{video_path.stem}.pt"
            
            # Save as PyTorch tensor file
            torch.save({
                'latents': latents,  # Shape: (T, C, H, W)
                'num_frames': len(frames),
                'original_shape': frames.shape,
                'latent_shape': latents.shape,
                'class_name': class_name,
                'class_idx': class_names.index(class_name),
                'video_name': video_path.name
            }, output_file)
            
            # Update metadata
            metadata["videos"][video_path.name] = {
                'class': class_name,
                'class_idx': class_names.index(class_name),
                'num_frames': len(frames),
                'original_shape': list(frames.shape),
                'latent_shape': list(latents.shape)
            }
            
            successful += 1
            
        except Exception as e:
            print(f"\n✗ Error processing {video_path.name}: {e}")
            failed += 1
            continue
    
    # Save metadata
    with open(output_path / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Processing complete!")
    print(f"{'='*60}")
    print(f"✓ Successfully processed: {successful} videos")
    print(f"✗ Failed: {failed} videos")
    print(f"\nOutput saved to: {output_path}")
    print(f"  - Latents: {latents_path}")
    print(f"  - Metadata: {output_path / 'metadata.json'}")
    print(f"  - Class labels: {output_path / 'class_labels.txt'}")


def main():
    parser = argparse.ArgumentParser(description="Tokenize UCF101_simple videos using VAE")
    parser.add_argument(
        "--input_dir",
        type=str,
        default="UCF101_simple",
        help="Input directory (UCF101_simple)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="UCF101_simple_tokenized",
        help="Output directory"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use (cuda or cpu)"
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=None,
        help="Maximum frames per video (None = all frames)"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Batch size for encoding frames"
    )
    
    args = parser.parse_args()
    
    print("="*60)
    print("UCF101_simple Video Tokenization")
    print("="*60)
    print(f"Input: {args.input_dir}")
    print(f"Output: {args.output_dir}")
    print(f"Device: {args.device}")
    print(f"Max frames: {args.max_frames if args.max_frames else 'All'}")
    print(f"Batch size: {args.batch_size}")
    print("="*60 + "\n")
    
    process_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        device=args.device,
        max_frames=args.max_frames,
        batch_size=args.batch_size
    )


if __name__ == "__main__":
    main()

