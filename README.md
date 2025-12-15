# ELN Heatmap Verification Project

Verification project for Efficient Localization Network (ELN) with heatmap aggregation.

## Features

- **3 Loss Modes**: `eq_only`, `eq_center`, `full`
- **2 Inference Methods**:
  - Method 1: Direct inference on full images
  - Method 2: Sliding window with heatmap aggregation
- **STL-10 Dataset**: Automatic download and preprocessing
- **Podman/Docker Support**: Containerized execution

## Project Structure
```
eln-heatmap-verification/
├── Dockerfile
├── .env
├── requirements.txt
├── data/images/          # Grayscale images (auto-generated)
├── src/
│   ├── download_data.py  # Data preparation
│   ├── config.py         # Configuration
│   ├── model.py          # ELN model
│   ├── losses.py         # Loss functions
│   ├── dataset.py        # Data loading
│   ├── train.py          # Training
│   ├── inference.py      # Inference
│   ├── visualize.py      # Visualization
│   └── main.py           # Main execution
├── models/               # Trained models
└── outputs/              # Results
    ├── method1/
    └── method2/
```

## Quick Start

### 1. Setup Environment
```bash
# Copy environment template
cp .env.example .env

# Edit .env as needed
nano .env
```

### 2. Build Container
```bash
# Using Podman
podman build -t eln-verify .

# Or using Docker
docker build -t eln-verify .
```

### 3. Download Data
```bash
podman run --rm -v $(pwd):/app eln-verify python src/download_data.py
```

### 4. Train Model
```bash
podman run --rm -v $(pwd):/app eln-verify python src/train.py
```

### 5. Run Inference
```bash
# Method 1 only
podman run --rm -v $(pwd):/app eln-verify python src/main.py --method 1

# Method 2 only
podman run --rm -v $(pwd):/app eln-verify python src/main.py --method 2

# Both methods
podman run --rm -v $(pwd):/app eln-verify python src/main.py --all
```

## Configuration (.env)

Key parameters:
```bash
# Model
K=8                    # Number of landmarks
HEATMAP_SIZE=128       # Heatmap resolution

# Training
EPOCHS=100             # Training epochs
BATCH_SIZE=8           # Batch size
LOSS_MODE=full         # eq_only | eq_center | full

# Sliding Window (Method 2)
CROP_SIZE=350          # Crop size
STRIDE=50              # Slide stride

# Visualization
MARK_RADIUS=5          # Landmark marker radius
MARK_THICKNESS=2       # Landmark marker thickness
```

## Loss Modes

1. **eq_only**: Equivariance loss only
2. **eq_center**: Equivariance + center equivariance
3. **full**: All losses (eq + center + aggregation)

## Output Structure
```
outputs/
├── method1/
│   └── *_landmarks.png         # Direct inference results
└── method2/
    ├── heatmaps/               # Individual K heatmaps
    │   └── *_heatmap_k*.png
    ├── aggregated/             # Aggregated heatmaps
    │   ├── *_agg_overlay.png   # Overlay on original
    │   └── *_agg_heatmap.png   # Heatmap only
    └── landmarks/              # Landmark markers
        └── *_landmarks.png
```

## License

MIT