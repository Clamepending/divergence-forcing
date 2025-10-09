"""
PyTorch Dataset for tokenized UCF101_simple videos.
Simple and efficient loading of pre-encoded latents.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import json
import random


class TokenizedVideoDataset(Dataset):
    """
    Dataset for loading pre-tokenized video latents.
    
    Args:
        tokenized_dir: Path to UCF101_simple_tokenized directory
        max_frames: Maximum number of frames to load per video (None = all)
        split: Optional train/val split (e.g., 0.8 for 80% train)
        mode: 'train' or 'val' (requires split to be set)
        transform: Optional transform to apply to latents
    """
    
    def __init__(self, tokenized_dir, max_frames=None, split=None, mode='train', transform=None):
        self.tokenized_dir = Path(tokenized_dir)
        self.latents_dir = self.tokenized_dir / "latents"
        self.max_frames = max_frames
        self.transform = transform
        
        # Load metadata
        with open(self.tokenized_dir / "metadata.json", "r") as f:
            self.metadata = json.load(f)
        
        # Load class labels
        self.class_names = self.metadata['class_names']
        self.num_classes = self.metadata['num_classes']
        
        # Get all latent files
        self.latent_files = sorted(list(self.latents_dir.glob("*/*.pt")))
        
        # Apply train/val split if specified
        if split is not None:
            random.seed(42)  # For reproducibility
            random.shuffle(self.latent_files)
            split_idx = int(len(self.latent_files) * split)
            
            if mode == 'train':
                self.latent_files = self.latent_files[:split_idx]
            elif mode == 'val':
                self.latent_files = self.latent_files[split_idx:]
            else:
                raise ValueError(f"mode must be 'train' or 'val', got {mode}")
        
        print(f"Loaded {len(self.latent_files)} videos ({mode} set)")
        print(f"Classes: {self.num_classes}")
    
    def __len__(self):
        return len(self.latent_files)
    
    def __getitem__(self, idx):
        """
        Returns:
            dict with keys:
                - 'latents': torch.Tensor of shape (T, C, H, W)
                - 'class_idx': int, class index
                - 'class_name': str, class name
                - 'num_frames': int, number of frames
                - 'video_name': str, video filename
        """
        latent_file = self.latent_files[idx]
        
        # Load the saved tensor
        data = torch.load(latent_file, map_location='cpu')
        
        latents = data['latents']  # Shape: (T, C, H, W)
        
        # Optionally limit frames
        if self.max_frames is not None and latents.shape[0] > self.max_frames:
            # Take first max_frames
            latents = latents[:self.max_frames]
        
        # Apply transform if provided
        if self.transform:
            latents = self.transform(latents)
        
        return {
            'latents': latents,
            'class_idx': data['class_idx'],
            'class_name': data['class_name'],
            'num_frames': latents.shape[0],
            'video_name': data['video_name']
        }
    
    def get_class_name(self, idx):
        """Get class name from index."""
        return self.class_names[idx]
    
    def get_class_idx(self, name):
        """Get class index from name."""
        return self.class_names.index(name)


def collate_fn_pad(batch):
    """
    Collate function that pads videos to the same length.
    
    Args:
        batch: List of dicts from __getitem__
    
    Returns:
        dict with batched tensors:
            - 'latents': (B, T_max, C, H, W) padded tensor
            - 'lengths': (B,) tensor of actual video lengths
            - 'class_idx': (B,) tensor of class indices
            - 'mask': (B, T_max) boolean mask (True for valid frames)
    """
    # Find max length in batch
    max_frames = max([item['num_frames'] for item in batch])
    
    batch_size = len(batch)
    first_latent = batch[0]['latents']
    C, H, W = first_latent.shape[1:]
    
    # Create padded tensor
    padded_latents = torch.zeros(batch_size, max_frames, C, H, W)
    lengths = torch.zeros(batch_size, dtype=torch.long)
    class_indices = torch.zeros(batch_size, dtype=torch.long)
    mask = torch.zeros(batch_size, max_frames, dtype=torch.bool)
    
    for i, item in enumerate(batch):
        latents = item['latents']
        T = latents.shape[0]
        
        padded_latents[i, :T] = latents
        lengths[i] = T
        class_indices[i] = item['class_idx']
        mask[i, :T] = True
    
    return {
        'latents': padded_latents,
        'lengths': lengths,
        'class_idx': class_indices,
        'mask': mask,
        'class_names': [item['class_name'] for item in batch],
        'video_names': [item['video_name'] for item in batch]
    }


def collate_fn_uniform(batch):
    """
    Collate function that samples uniform-length subsequences.
    
    Args:
        batch: List of dicts from __getitem__
    
    Returns:
        dict with batched tensors (all same length)
    """
    # Find min length in batch
    min_frames = min([item['num_frames'] for item in batch])
    
    batch_size = len(batch)
    first_latent = batch[0]['latents']
    C, H, W = first_latent.shape[1:]
    
    # Create uniform tensor
    uniform_latents = torch.zeros(batch_size, min_frames, C, H, W)
    class_indices = torch.zeros(batch_size, dtype=torch.long)
    
    for i, item in enumerate(batch):
        latents = item['latents']
        # Take first min_frames
        uniform_latents[i] = latents[:min_frames]
        class_indices[i] = item['class_idx']
    
    return {
        'latents': uniform_latents,
        'class_idx': class_indices,
        'class_names': [item['class_name'] for item in batch],
        'video_names': [item['video_name'] for item in batch]
    }


# Example usage
if __name__ == "__main__":
    # Create dataset
    dataset = TokenizedVideoDataset(
        tokenized_dir="UCF101_simple_tokenized",
        max_frames=16,
        split=0.8,
        mode='train'
    )
    
    print(f"\nDataset size: {len(dataset)}")
    print(f"Number of classes: {dataset.num_classes}")
    
    # Test loading one sample
    sample = dataset[0]
    print(f"\nSample:")
    print(f"  Latents shape: {sample['latents'].shape}")
    print(f"  Class: {sample['class_name']} (idx: {sample['class_idx']})")
    print(f"  Video: {sample['video_name']}")
    print(f"  Frames: {sample['num_frames']}")
    
    # Create dataloader with padding
    dataloader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        collate_fn=collate_fn_pad,
        num_workers=0
    )
    
    # Test batch loading
    batch = next(iter(dataloader))
    print(f"\nBatch (with padding):")
    print(f"  Latents shape: {batch['latents'].shape}")
    print(f"  Lengths: {batch['lengths']}")
    print(f"  Class indices: {batch['class_idx']}")
    print(f"  Mask shape: {batch['mask'].shape}")
    
    # Test uniform length collation
    dataloader_uniform = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        collate_fn=collate_fn_uniform,
        num_workers=0
    )
    
    batch_uniform = next(iter(dataloader_uniform))
    print(f"\nBatch (uniform length):")
    print(f"  Latents shape: {batch_uniform['latents'].shape}")
    print(f"  Class indices: {batch_uniform['class_idx']}")

