# UCF-101 Dataset Information

## Dataset Properties
- **FPS**: 25
- **Original Resolution**: 320 x 240
- **UCF101_simple Resolution**: 64 x 64
- **Duration**: Variable (average ~17 seconds)
- **Total Videos**: 13,320
- **Action Categories**: 101

## Setup Instructions

### Option 1: Automated Setup (Recommended)
Run the bash script to automatically download, extract, and create the UCF101_simple dataset:

```bash
cd videodata_experiment
./create_ucf101_simple.sh
```

This script will:
1. Download UCF-101 dataset from https://www.crcv.ucf.edu/data/UCF101.php
2. Extract the RAR file
3. Install required dependencies (unrar, opencv, tqdm)
4. Create the 64x64 scaled version (UCF101_simple)
5. Clean up temporary files

### Option 2: Manual Setup
If you already have the UCF-101 dataset downloaded:

1. Download from https://www.crcv.ucf.edu/data/UCF101.php
2. Extract to `videodata_experiment/UCF-101/`
3. Run the processing script:
   ```bash
   python3 create_ucf101_simple.py
   ```

## Dataset Structure
```
videodata_experiment/
├── UCF-101/              # Original dataset (320x240, ~6.8GB)
│   ├── ApplyEyeMakeup/
│   ├── ApplyLipstick/
│   └── ... (101 categories)
└── UCF101_simple/        # Processed dataset (64x64, smaller)
    ├── ApplyEyeMakeup/
    ├── ApplyLipstick/
    └── ... (101 categories)
```

## Visualization
To visualize and analyze the dataset properties:
```bash
python3 visualize_video.py
```

This will show video properties, extract sample frames, and display dataset statistics.

