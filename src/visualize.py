"""Visualization utilities."""
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib import cm


def draw_landmarks(image, landmarks, radius=5, thickness=2):
    """
    Draw landmarks on image with different colors for each landmark.
    
    Args:
        image: (H, W) or (H, W, 1) grayscale numpy array [0, 255]
        landmarks: (K, 2) numpy array of (x, y) coordinates
        radius: Circle radius
        thickness: Circle thickness
    
    Returns:
        image_vis: (H, W, 3) BGR image with landmarks
    """
    # Convert to BGR
    if len(image.shape) == 2:
        image_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        image_bgr = cv2.cvtColor(image.squeeze(), cv2.COLOR_GRAY2BGR)
    
    # Define colors for K landmarks (using colormap)
    K = len(landmarks)
    colors = cm.get_cmap('rainbow')(np.linspace(0, 1, K))
    colors = (colors[:, :3] * 255).astype(np.uint8)  # Convert to BGR
    
    # Draw each landmark
    for i, (x, y) in enumerate(landmarks):
        color = tuple(colors[i][::-1].tolist())  # RGB to BGR
        cv2.circle(image_bgr, (int(x), int(y)), radius, color, thickness)
    
    return image_bgr


def visualize_heatmap(heatmap, cmap='jet', alpha=0.6):
    """
    Convert heatmap to colored visualization.
    
    Args:
        heatmap: (H, W) numpy array [0, 1]
        cmap: Colormap name
        alpha: Transparency
    
    Returns:
        heatmap_colored: (H, W, 3) RGB image
    """
    # Apply colormap
    colormap = cm.get_cmap(cmap)
    heatmap_colored = colormap(heatmap)[:, :, :3]  # Remove alpha channel
    heatmap_colored = (heatmap_colored * 255).astype(np.uint8)
    
    return heatmap_colored


def overlay_heatmap(image, heatmap, alpha=0.5):
    """
    Overlay heatmap on image.
    
    Args:
        image: (H, W) grayscale numpy array [0, 255]
        heatmap: (H, W) numpy array [0, 1]
        alpha: Overlay transparency
    
    Returns:
        overlay: (H, W, 3) RGB image
    """
    # Convert image to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    
    # Resize heatmap if needed
    if heatmap.shape != image.shape:
        heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    
    # Convert heatmap to colored
    heatmap_colored = visualize_heatmap(heatmap)
    
    # Blend
    overlay = cv2.addWeighted(image_rgb, 1 - alpha, heatmap_colored, alpha, 0)
    
    return overlay


def aggregate_heatmaps(heatmaps_list, positions_list, output_size):
    """
    Aggregate heatmaps from multiple patches.
    
    Args:
        heatmaps_list: List of (K, H, W) heatmaps
        positions_list: List of (top, left) positions
        output_size: (H_out, W_out) output size
    
    Returns:
        aggregated: (K, H_out, W_out) aggregated heatmaps
    """
    K = heatmaps_list[0].shape[0]
    H_out, W_out = output_size
    
    aggregated = np.zeros((K, H_out, W_out), dtype=np.float32)
    count = np.zeros((H_out, W_out), dtype=np.float32)
    
    for heatmaps, (top, left) in zip(heatmaps_list, positions_list):
        _, H_patch, W_patch = heatmaps.shape
        
        # Scale heatmap to original patch size in output
        # (Assuming heatmaps are from cropped patches)
        bottom = min(top + H_patch, H_out)
        right = min(left + W_patch, W_out)
        
        # Resize heatmap to fit
        h_target = bottom - top
        w_target = right - left
        
        for k in range(K):
            heatmap_resized = cv2.resize(heatmaps[k], (w_target, h_target))
            aggregated[k, top:bottom, left:right] += heatmap_resized
        
        count[top:bottom, left:right] += 1
    
    # Average
    count = np.maximum(count, 1)  # Avoid division by zero
    aggregated = aggregated / count[np.newaxis, :, :]
    
    return aggregated


def tensor_to_numpy(tensor):
    """Convert torch tensor to numpy array."""
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().numpy()
    return tensor