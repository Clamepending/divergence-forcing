#!/bin/bash

# Script to create UCF101_simple dataset from UCF-101
# This script downloads UCF-101, extracts it, and creates a smaller 64x64 version

set -e  # Exit on error

echo "=========================================="
echo "UCF101_simple Dataset Creation Script"
echo "=========================================="
echo ""

# Check if UCF-101 already exists
if [ -d "UCF-101" ]; then
    echo "✓ UCF-101 directory already exists, skipping download"
else
    echo "Step 1: Downloading UCF-101 dataset..."
    if [ -f "UCF101.rar" ]; then
        echo "✓ UCF101.rar already downloaded, skipping download"
    else
        wget --no-check-certificate https://www.crcv.ucf.edu/data/UCF101/UCF101.rar
        echo "✓ Download complete"
    fi
    
    echo ""
    echo "Step 2: Checking for unrar..."
    if ! command -v unrar &> /dev/null; then
        echo "unrar not found, installing..."
        sudo apt update && sudo apt install -y unrar
    else
        echo "✓ unrar is already installed"
    fi
    
    echo ""
    echo "Step 3: Extracting UCF101.rar..."
    unrar x UCF101.rar
    echo "✓ Extraction complete"
    
    echo ""
    echo "Step 4: Cleaning up..."
    rm UCF101.rar
    echo "✓ Removed UCF101.rar"
fi

echo ""
echo "Step 5: Checking for required Python packages..."
# Check if opencv-python is installed
python3 -c "import cv2" 2>/dev/null || {
    echo "OpenCV not found, installing..."
    sudo apt install -y python3-opencv
}
echo "✓ OpenCV is available"

# Check if tqdm is installed
python3 -c "import tqdm" 2>/dev/null || {
    echo "tqdm not found, installing..."
    pip3 install tqdm --break-system-packages || pip3 install tqdm
}
echo "✓ tqdm is available"

echo ""
echo "Step 6: Creating UCF101_simple dataset (64x64 resolution)..."
echo "This will take a while (processing 13,320 videos)..."
echo ""

# Create the Python script inline
cat > /tmp/create_ucf101_simple_temp.py << 'ENDOFPYTHON'
import cv2
import os
import numpy as np
from pathlib import Path
import shutil
from tqdm import tqdm

def process_video(input_path, output_path, target_size=(64, 64)):
    """
    Process a single video: crop from 320x240 to 240x240, then scale to 64x64
    """
    cap = cv2.VideoCapture(str(input_path))
    
    if not cap.isOpened():
        print(f"Error: Could not open video {input_path}")
        return False
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Verify input dimensions
    if width != 320 or height != 240:
        print(f"Warning: Expected 320x240, got {width}x{height} for {input_path}")
        # Still process, but adjust crop accordingly
    
    # Calculate center crop for 240x240
    crop_x = (width - 240) // 2
    crop_y = (height - 240) // 2
    
    # Create output directory if it doesn't exist
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, target_size)
    
    if not out.isOpened():
        print(f"Error: Could not create output video {output_path}")
        cap.release()
        return False
    
    # Process each frame
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Crop to 240x240 (center crop)
        if width == 320 and height == 240:
            cropped = frame[crop_y:crop_y+240, crop_x:crop_x+240]
        else:
            # Fallback: resize to 240x240
            cropped = cv2.resize(frame, (240, 240))
        
        # Scale down to target size (64x64)
        resized = cv2.resize(cropped, target_size, interpolation=cv2.INTER_AREA)
        
        # Write frame to output video
        out.write(resized)
        frame_idx += 1
    
    # Release everything
    cap.release()
    out.release()
    
    return True

def main():
    input_dir = Path("UCF-101")
    output_dir = Path("UCF101_simple")
    
    if not input_dir.exists():
        print(f"Error: {input_dir} directory not found!")
        return
    
    # Get all video files
    video_files = list(input_dir.rglob("*.avi"))
    
    if not video_files:
        print("No .avi files found in UCF-101 directory")
        return
    
    print(f"Found {len(video_files)} videos to process")
    print(f"Output directory: {output_dir.absolute()}")
    print()
    
    # Process all videos
    success_count = 0
    failed_count = 0
    
    for video_path in tqdm(video_files, desc="Processing videos"):
        # Create output path maintaining directory structure
        relative_path = video_path.relative_to(input_dir)
        output_path = output_dir / relative_path
        
        # Skip if already processed
        if output_path.exists():
            success_count += 1
            continue
        
        # Process video
        if process_video(video_path, output_path):
            success_count += 1
        else:
            failed_count += 1
    
    print()
    print("=" * 60)
    print(f"Processing complete!")
    print(f"  Successfully processed: {success_count}")
    print(f"  Failed: {failed_count}")
    print(f"  Output directory: {output_dir.absolute()}")
    print("=" * 60)

if __name__ == "__main__":
    main()
ENDOFPYTHON

# Run the Python script
python3 /tmp/create_ucf101_simple_temp.py

# Clean up temporary script
rm /tmp/create_ucf101_simple_temp.py

echo ""
echo "=========================================="
echo "✓ UCF101_simple dataset created successfully!"
echo "=========================================="
echo ""
echo "Dataset locations:"
echo "  Original (320x240): UCF-101/"
echo "  Processed (64x64):  UCF101_simple/"
echo ""
echo "You can now use UCF101_simple for your experiments!"

