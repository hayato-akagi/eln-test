"""Inference methods for ELN."""
import sys
from pathlib import Path
import torch
import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))
from config import Config
from model import ELN
from visualize import draw_landmarks, overlay_heatmap, aggregate_heatmaps, tensor_to_numpy, visualize_heatmap_grid


def load_model(checkpoint_path, device):
    """Load trained ELN model."""
    model = ELN(k_landmarks=Config.K, heatmap_size=Config.HEATMAP_SIZE).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✓ Loaded model from {checkpoint_path}")
    return model


def method1_direct_inference(model, device, output_dir):
    """
    Method 1: Direct inference on full images.
    """
    print("\n" + "=" * 60)
    print("Method 1: Direct Inference")
    print("=" * 60)
    
    output_dir = Path(output_dir) / 'method1'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get image paths
    image_paths = sorted(list(Config.DATA_DIR.glob('*.png'))[:Config.NUM_INFERENCE_SAMPLES])
    
    for img_path in tqdm(image_paths, desc="Processing images"):
        print(f"\n--- Processing: {img_path.name} ---")
        
        # Load image
        img = Image.open(img_path).convert('L')
        img_np = np.array(img)
        
        # Resize to model input size
        img_resized = cv2.resize(img_np, (Config.RESIZE_TO, Config.RESIZE_TO))
        
        # Convert to tensor
        img_tensor = torch.from_numpy(img_resized).float().unsqueeze(0).unsqueeze(0) / 255.0
        img_tensor = img_tensor.to(device)
        
        # Inference
        with torch.no_grad():
            heatmaps = model(img_tensor)  # (1, K, H, W)
            landmarks = model.spatial_softmax(heatmaps)  # (1, K, 2)
        
        # Convert to numpy
        landmarks_np = tensor_to_numpy(landmarks[0])  # (K, 2)
        heatmaps_np = tensor_to_numpy(heatmaps[0])  # (K, H, W)
        
        # Scale landmarks to image size
        scale_x = Config.RESIZE_TO / Config.HEATMAP_SIZE
        scale_y = Config.RESIZE_TO / Config.HEATMAP_SIZE
        landmarks_np[:, 0] *= scale_x
        landmarks_np[:, 1] *= scale_y
        
        # Visualize heatmaps grid
        heatmap_grid_path = output_dir / f"{img_path.stem}_heatmap_grid.png"
        visualize_heatmap_grid(heatmaps_np, heatmap_grid_path)
        
        # Draw landmarks with numbers
        img_vis = draw_landmarks(
            img_resized,
            landmarks_np,
            radius=Config.MARK_RADIUS,
            thickness=Config.MARK_THICKNESS,
            show_numbers=True,
            show_connections=True
        )
        
        # Save
        output_path = output_dir / f"{img_path.stem}_landmarks.png"
        cv2.imwrite(str(output_path), img_vis)
    
    print(f"\n✓ Saved {len(image_paths)} images to {output_dir}")

def method2_sliding_window_inference(model, device, output_dir):
    """
    Method 2: Sliding window inference with heatmap aggregation.
    
    Input: Cropped patches from sliding window
    Output: Aggregated heatmaps + landmarks
    """
    print("\n" + "=" * 60)
    print("Method 2: Sliding Window Inference")
    print("=" * 60)
    
    output_dir = Path(output_dir) / 'method2'
    (output_dir / 'heatmaps').mkdir(parents=True, exist_ok=True)
    (output_dir / 'aggregated').mkdir(parents=True, exist_ok=True)
    (output_dir / 'landmarks').mkdir(parents=True, exist_ok=True)
    
    # Get image paths
    image_paths = sorted(list(Config.DATA_DIR.glob('*.png'))[:Config.NUM_INFERENCE_SAMPLES])
    
    for img_path in tqdm(image_paths, desc="Processing images"):
        # Load image
        img = Image.open(img_path).convert('L')
        img_np = np.array(img)
        
        # Resize to model input size
        img_resized = cv2.resize(img_np, (Config.RESIZE_TO, Config.RESIZE_TO))
        
        # Generate sliding window crops
        heatmaps_list = []
        positions_list = []
        
        for top in range(0, Config.RESIZE_TO - Config.CROP_SIZE + 1, Config.STRIDE):
            for left in range(0, Config.RESIZE_TO - Config.CROP_SIZE + 1, Config.STRIDE):
                # Crop patch
                patch = img_resized[top:top+Config.CROP_SIZE, left:left+Config.CROP_SIZE]
                
                # Resize patch to model input
                patch_resized = cv2.resize(patch, (Config.RESIZE_TO, Config.RESIZE_TO))
                
                # Convert to tensor
                patch_tensor = torch.from_numpy(patch_resized).float().unsqueeze(0).unsqueeze(0) / 255.0
                patch_tensor = patch_tensor.to(device)
                
                # Inference
                with torch.no_grad():
                    heatmaps = model(patch_tensor)  # (1, K, H, W)
                
                # Store heatmaps and position
                heatmaps_np = tensor_to_numpy(heatmaps[0])  # (K, H, W)
                heatmaps_list.append(heatmaps_np)
                positions_list.append((top, left))
        
        # Aggregate heatmaps
        aggregated = aggregate_heatmaps(
            heatmaps_list,
            positions_list,
            (Config.RESIZE_TO, Config.RESIZE_TO)
        )  # (K, H, W)
        
        # Save individual heatmaps
        for k in range(Config.K):
            heatmap_vis = overlay_heatmap(img_resized, aggregated[k])
            heatmap_path = output_dir / 'heatmaps' / f"{img_path.stem}_heatmap_k{k}.png"
            cv2.imwrite(str(heatmap_path), heatmap_vis)
        
        # Aggregate all heatmaps for visualization
        aggregated_sum = aggregated.sum(axis=0)  # (H, W)
        aggregated_sum = aggregated_sum / aggregated_sum.max()  # Normalize
        
        # Save aggregated overlay
        agg_overlay = overlay_heatmap(img_resized, aggregated_sum)
        overlay_path = output_dir / 'aggregated' / f"{img_path.stem}_agg_overlay.png"
        cv2.imwrite(str(overlay_path), agg_overlay)
        
        # Save heatmap only
        heatmap_colored = (aggregated_sum * 255).astype(np.uint8)
        heatmap_colored = cv2.applyColorMap(heatmap_colored, cv2.COLORMAP_JET)
        heatmap_path = output_dir / 'aggregated' / f"{img_path.stem}_agg_heatmap.png"
        cv2.imwrite(str(heatmap_path), heatmap_colored)
        
        # Extract landmarks from aggregated heatmaps
        aggregated_tensor = torch.from_numpy(aggregated).unsqueeze(0).to(device)  # (1, K, H, W)
        with torch.no_grad():
            landmarks = model.spatial_softmax(aggregated_tensor)  # (1, K, 2)
        
        landmarks_np = tensor_to_numpy(landmarks[0])  # (K, 2)
        
        # Scale landmarks
        scale_x = Config.RESIZE_TO / Config.HEATMAP_SIZE
        scale_y = Config.RESIZE_TO / Config.HEATMAP_SIZE
        landmarks_np[:, 0] *= scale_x
        landmarks_np[:, 1] *= scale_y
        
        # Draw landmarks
        img_landmarks = draw_landmarks(
            img_resized,
            landmarks_np,
            radius=Config.MARK_RADIUS,
            thickness=Config.MARK_THICKNESS
        )
        
        # Save
        landmark_path = output_dir / 'landmarks' / f"{img_path.stem}_landmarks.png"
        cv2.imwrite(str(landmark_path), img_landmarks)
    
    print(f"✓ Saved results to {output_dir}")