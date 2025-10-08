import cv2
import numpy as np
import os
import sys
from pathlib import Path

def analyze_video(video_path):
    """
    Analyze a video file and return its properties
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return None
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frame_count / fps if fps > 0 else 0
    
    # Read first frame to get actual shape
    ret, first_frame = cap.read()
    if ret:
        actual_shape = first_frame.shape
    else:
        actual_shape = None
    
    cap.release()
    
    return {
        'fps': fps,
        'frame_count': frame_count,
        'width': width,
        'height': height,
        'duration': duration,
        'actual_shape': actual_shape,
        'file_size': os.path.getsize(video_path)
    }

def visualize_video_frames(video_path, num_frames=5):
    """
    Extract and display first few frames from a video
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return
    
    frames = []
    frame_indices = []
    
    # Calculate frame indices to sample
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames > 0:
        step = max(1, total_frames // num_frames)
        indices = list(range(0, total_frames, step))[:num_frames]
    else:
        indices = list(range(num_frames))
    
    for i, frame_idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        
        if ret:
            frames.append(frame)
            frame_indices.append(frame_idx)
        else:
            break
    
    cap.release()
    
    return frames, frame_indices

def main():
    # Path to UCF101_simple dataset
    ucf_path = Path("UCF101_simple")
    
    if not ucf_path.exists():
        print(f"Error: UCF101_simple directory not found at {ucf_path}")
        print("Please make sure the processed dataset exists")
        return
    
    # Find first video file
    video_files = list(ucf_path.rglob("*.avi"))
    
    if not video_files:
        print("No .avi files found in UCF101_simple directory")
        return
    
    # Analyze first video
    first_video = video_files[0]
    print(f"Analyzing video: {first_video}")
    print("=" * 60)
    
    # Get video properties
    props = analyze_video(str(first_video))
    
    if props:
        print("Video Properties:")
        print(f"  File: {first_video.name}")
        print(f"  Path: {first_video}")
        print(f"  File size: {props['file_size'] / (1024*1024):.2f} MB")
        print(f"  Resolution: {props['width']} x {props['height']}")
        print(f"  FPS: {props['fps']:.2f}")
        print(f"  Frame count: {props['frame_count']}")
        print(f"  Duration: {props['duration']:.2f} seconds")
        print(f"  Actual frame shape: {props['actual_shape']}")
        print()
        
        # Extract and save sample frames
        print("Extracting sample frames...")
        frames, frame_indices = visualize_video_frames(str(first_video), num_frames=5)
        
        if frames:
            print(f"Extracted {len(frames)} frames at indices: {frame_indices}")
            
            # Save frames as images
            output_dir = Path("sample_frames")
            output_dir.mkdir(exist_ok=True)
            
            for i, (frame, frame_idx) in enumerate(zip(frames, frame_indices)):
                frame_path = output_dir / f"frame_{frame_idx:04d}.jpg"
                cv2.imwrite(str(frame_path), frame)
                print(f"  Saved frame {frame_idx} to {frame_path}")
            
            print(f"\nSample frames saved to: {output_dir.absolute()}")
        
        # Dataset statistics
        print("\nDataset Statistics:")
        print(f"  Total video files: {len(video_files)}")
        
        # Get all action categories
        categories = sorted([d.name for d in ucf_path.iterdir() if d.is_dir()])
        print(f"  Action categories: {len(categories)}")
        print(f"  First 10 categories: {categories[:10]}")
        
        # Sample a few more videos for statistics
        print("\nAnalyzing sample of videos...")
        sample_videos = video_files[:10]  # Analyze first 10 videos
        
        all_props = []
        for video in sample_videos:
            props = analyze_video(str(video))
            if props:
                all_props.append(props)
        
        if all_props:
            avg_fps = np.mean([p['fps'] for p in all_props])
            avg_duration = np.mean([p['duration'] for p in all_props])
            avg_frames = np.mean([p['frame_count'] for p in all_props])
            resolutions = [(p['width'], p['height']) for p in all_props]
            unique_resolutions = list(set(resolutions))
            
            print(f"  Average FPS: {avg_fps:.2f}")
            print(f"  Average duration: {avg_duration:.2f} seconds")
            print(f"  Average frame count: {avg_frames:.0f}")
            print(f"  Unique resolutions: {unique_resolutions}")
    
    else:
        print("Failed to analyze video")

if __name__ == "__main__":
    main()
