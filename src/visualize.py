"""Visualization utilities."""
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib import cm


def draw_landmarks(image, landmarks, radius=5, thickness=2, show_numbers=True, show_connections=False):
    """
    Draw landmarks on image with different colors for each landmark.
    
    Args:
        image: (H, W) or (H, W, 1) grayscale numpy array [0, 255]
        landmarks: (K, 2) numpy array of (x, y) coordinates
        radius: Circle radius
        thickness: Circle thickness
        show_numbers: Whether to show landmark numbers
        show_connections: Whether to draw lines between landmarks
    
    Returns:
        image_vis: (H, W, 3) BGR image with landmarks
    """
    # Convert to BGR
    if len(image.shape) == 2:
        image_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        image_bgr = cv2.cvtColor(image.squeeze(), cv2.COLOR_GRAY2BGR)
    
    K = len(landmarks)
    
    # Define colors for K landmarks (using colormap)
    colors = cm.get_cmap('rainbow')(np.linspace(0, 1, K))
    colors = (colors[:, :3] * 255).astype(np.uint8)  # RGB
    
    # Print landmark coordinates for debugging
    print(f"\nLandmark coordinates (K={K}):")
    for i, (x, y) in enumerate(landmarks):
        print(f"  Landmark {i}: ({x:.2f}, {y:.2f})")
    
    # Check if all landmarks are at the same position
    unique_positions = np.unique(landmarks.round(), axis=0)
    if len(unique_positions) < K:
        print(f"⚠ Warning: Only {len(unique_positions)} unique positions out of {K} landmarks!")
        print("  This suggests landmarks are collapsing to the same location.")
    
    # Draw connections between landmarks (optional)
    if show_connections and K > 1:
        for i in range(K - 1):
            pt1 = (int(landmarks[i, 0]), int(landmarks[i, 1]))
            pt2 = (int(landmarks[i + 1, 0]), int(landmarks[i + 1, 1]))
            color = tuple(colors[i][::-1].tolist())  # RGB to BGR
            cv2.line(image_bgr, pt1, pt2, color, 1)
    
    # Draw each landmark
    for i, (x, y) in enumerate(landmarks):
        color = tuple(colors[i][::-1].tolist())  # RGB to BGR
        center = (int(x), int(y))
        
        # Draw outer circle (white border for visibility)
        cv2.circle(image_bgr, center, radius + 2, (255, 255, 255), 2)
        
        # Draw inner circle (colored)
        cv2.circle(image_bgr, center, radius, color, thickness)
        
        # Draw landmark number
        if show_numbers:
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            text_thickness = 1
            text = str(i)
            
            # Get text size for background
            (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, text_thickness)
            
            # Draw background rectangle
            text_pos = (int(x) + radius + 5, int(y) + 5)
            cv2.rectangle(
                image_bgr,
                (text_pos[0] - 2, text_pos[1] - text_h - 2),
                (text_pos[0] + text_w + 2, text_pos[1] + 2),
                (0, 0, 0),
                -1
            )
            
            # Draw text
            cv2.putText(image_bgr, text, text_pos, font, font_scale, color, text_thickness)
    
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


def visualize_heatmap_grid(heatmaps, save_path):
    """
    Visualize all K heatmaps in a grid.
    
    Args:
        heatmaps: (K, H, W) numpy array
        save_path: Path to save visualization
    """
    K = heatmaps.shape[0]
    
    # Create grid
    cols = 4
    rows = (K + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
    axes = axes.flatten() if K > 1 else [axes]
    
    for k in range(K):
        axes[k].imshow(heatmaps[k], cmap='jet')
        axes[k].set_title(f'Landmark {k}')
        axes[k].axis('off')
    
    # Hide empty subplots
    for k in range(K, len(axes)):
        axes[k].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved heatmap grid to {save_path}")