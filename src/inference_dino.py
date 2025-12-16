"""Inference for DINO-based model."""
import sys
from pathlib import Path
import torch
import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm

sys.path.append(str(Path(__file__).parent))
from config import Config
from model_dino import DINOLandmarkDetector
from visualize import draw_landmarks, overlay_heatmap, aggregate_heatmaps, tensor_to_numpy


def load_dino_model(checkpoint_path, device):
    """Load trained DINO model."""
    model = DINOLandmarkDetector(
        k_landmarks=Config.K,
        heatmap_size=Config.HEATMAP_SIZE,
        model_name=Config.DINO_MODEL,
        pretrained=False  # Load from checkpoint
    ).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✓ Loaded DINO model from {checkpoint_path}")
    return model


def dino_method1_inference(model, device, output_dir):
    """Method 1: Direct inference."""
    print("\n" + "=" * 60)
    print("DINO Method 1: Direct Inference")
    print("=" * 60)
    
    output_dir = Path(output_dir) / 'dino_method1'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    image_paths = sorted(list(Config.DATA_DIR.glob('*.png'))[:Config.NUM_INFERENCE_SAMPLES])
    
    for img_path in tqdm(image_paths, desc="Processing"):
        img = Image.open(img_path).convert('L')
        img_np = np.array(img)
        img_resized = cv2.resize(img_np, (Config.RESIZE_TO, Config.RESIZE_TO))
        
        img_tensor = torch.from_numpy(img_resized).float().unsqueeze(0).unsqueeze(0) / 255.0
        img_tensor = img_tensor.to(device)
        
        with torch.no_grad():
            heatmaps = model(img_tensor)
            landmarks = model.spatial_softmax(heatmaps)
        
        landmarks_np = tensor_to_numpy(landmarks[0])
        scale_x = Config.RESIZE_TO / Config.HEATMAP_SIZE
        scale_y = Config.RESIZE_TO / Config.HEATMAP_SIZE
        landmarks_np[:, 0] *= scale_x
        landmarks_np[:, 1] *= scale_y
        
        img_vis = draw_landmarks(img_resized, landmarks_np, Config.MARK_RADIUS, Config.MARK_THICKNESS)
        
        output_path = output_dir / f"{img_path.stem}_landmarks.png"
        cv2.imwrite(str(output_path), img_vis)
    
    print(f"✓ Saved to {output_dir}")


def dino_method2_inference(model, device, output_dir):
    """Method 2: Sliding window."""
    print("\n" + "=" * 60)
    print("DINO Method 2: Sliding Window")
    print("=" * 60)
    
    output_dir = Path(output_dir) / 'dino_method2'
    (output_dir / 'heatmaps').mkdir(parents=True, exist_ok=True)
    (output_dir / 'aggregated').mkdir(parents=True, exist_ok=True)
    (output_dir / 'landmarks').mkdir(parents=True, exist_ok=True)
    
    image_paths = sorted(list(Config.DATA_DIR.glob('*.png'))[:Config.NUM_INFERENCE_SAMPLES])
    
    for img_path in tqdm(image_paths, desc="Processing"):
        img = Image.open(img_path).convert('L')
        img_np = np.array(img)
        img_resized = cv2.resize(img_np, (Config.RESIZE_TO, Config.RESIZE_TO))
        
        heatmaps_list = []
        positions_list = []
        
        for top in range(0, Config.RESIZE_TO - Config.CROP_SIZE + 1, Config.STRIDE):
            for left in range(0, Config.RESIZE_TO - Config.CROP_SIZE + 1, Config.STRIDE):
                patch = img_resized[top:top+Config.CROP_SIZE, left:left+Config.CROP_SIZE]
                patch_resized = cv2.resize(patch, (Config.RESIZE_TO, Config.RESIZE_TO))
                
                patch_tensor = torch.from_numpy(patch_resized).float().unsqueeze(0).unsqueeze(0) / 255.0
                patch_tensor = patch_tensor.to(device)
                
                with torch.no_grad():
                    heatmaps = model(patch_tensor)
                
                heatmaps_np = tensor_to_numpy(heatmaps[0])
                heatmaps_list.append(heatmaps_np)
                positions_list.append((top, left))
        
        aggregated = aggregate_heatmaps(heatmaps_list, positions_list, (Config.RESIZE_TO, Config.RESIZE_TO))
        
        # Save individual heatmaps
        for k in range(Config.K):
            heatmap_vis = overlay_heatmap(img_resized, aggregated[k])
            heatmap_path = output_dir / 'heatmaps' / f"{img_path.stem}_heatmap_k{k}.png"
            cv2.imwrite(str(heatmap_path), heatmap_vis)
        
        # Aggregated visualization
        aggregated_sum = aggregated.sum(axis=0)
        aggregated_sum = aggregated_sum / aggregated_sum.max()
        
        agg_overlay = overlay_heatmap(img_resized, aggregated_sum)
        overlay_path = output_dir / 'aggregated' / f"{img_path.stem}_agg_overlay.png"
        cv2.imwrite(str(overlay_path), agg_overlay)
        
        # Landmarks
        aggregated_tensor = torch.from_numpy(aggregated).unsqueeze(0).to(device)
        with torch.no_grad():
            landmarks = model.spatial_softmax(aggregated_tensor)
        
        landmarks_np = tensor_to_numpy(landmarks[0])
        scale_x = Config.RESIZE_TO / Config.HEATMAP_SIZE
        scale_y = Config.RESIZE_TO / Config.HEATMAP_SIZE
        landmarks_np[:, 0] *= scale_x
        landmarks_np[:, 1] *= scale_y
        
        img_landmarks = draw_landmarks(img_resized, landmarks_np, Config.MARK_RADIUS, Config.MARK_THICKNESS)
        landmark_path = output_dir / 'landmarks' / f"{img_path.stem}_landmarks.png"
        cv2.imwrite(str(landmark_path), img_landmarks)
    
    print(f"✓ Saved to {output_dir}")