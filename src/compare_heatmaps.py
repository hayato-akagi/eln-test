"""Compare ELN and DINO heatmaps side by side."""
import sys
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm

sys.path.append(str(Path(__file__).parent))
from config import Config


def create_comparison_grid(eln_path, dino_path, output_path):
    """
    Create side-by-side comparison of ELN and DINO results.
    
    Args:
        eln_path: Path to ELN image
        dino_path: Path to DINO image
        output_path: Path to save comparison
    """
    # Load images
    eln_img = cv2.imread(str(eln_path))
    dino_img = cv2.imread(str(dino_path))
    
    if eln_img is None or dino_img is None:
        print(f"⚠ Failed to load: {eln_path} or {dino_path}")
        return
    
    # Resize to same size if different
    h, w = eln_img.shape[:2]
    dino_img = cv2.resize(dino_img, (w, h))
    
    # Add labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.0
    thickness = 2
    color = (255, 255, 255)
    
    cv2.putText(eln_img, 'ELN', (10, 40), font, font_scale, color, thickness)
    cv2.putText(dino_img, 'DINO', (10, 40), font, font_scale, color, thickness)
    
    # Concatenate horizontally
    comparison = np.hstack([eln_img, dino_img])
    
    # Save
    cv2.imwrite(str(output_path), comparison)


def compare_all_results():
    """Compare all ELN and DINO results."""
    Config.setup_directories()
    
    output_dir = Config.OUTPUT_DIR / 'comparisons'
    output_dir.mkdir(exist_ok=True)
    
    print("=" * 60)
    print("Creating ELN vs DINO Comparisons")
    print("=" * 60)
    
    # Method 1 comparisons
    print("\n1. Method 1 (Direct Inference)")
    eln_method1 = Config.OUTPUT_DIR / 'method1'
    dino_method1 = Config.OUTPUT_DIR / 'dino_method1'
    
    if eln_method1.exists() and dino_method1.exists():
        eln_files = sorted(eln_method1.glob('*_landmarks.png'))
        for eln_file in tqdm(eln_files, desc="Method 1"):
            dino_file = dino_method1 / eln_file.name
            if dino_file.exists():
                output_file = output_dir / f"method1_{eln_file.name}"
                create_comparison_grid(eln_file, dino_file, output_file)
        print(f"✓ Saved to {output_dir}/method1_*.png")
    
    # Method 2 - Aggregated overlays
    print("\n2. Method 2 (Aggregated Heatmap Overlays)")
    eln_method2 = Config.OUTPUT_DIR / 'method2' / 'aggregated'
    dino_method2 = Config.OUTPUT_DIR / 'dino_method2' / 'aggregated'
    
    if eln_method2.exists() and dino_method2.exists():
        eln_files = sorted(eln_method2.glob('*_agg_overlay.png'))
        for eln_file in tqdm(eln_files, desc="Method 2 Overlay"):
            dino_file = dino_method2 / eln_file.name
            if dino_file.exists():
                output_file = output_dir / f"method2_overlay_{eln_file.name}"
                create_comparison_grid(eln_file, dino_file, output_file)
        print(f"✓ Saved to {output_dir}/method2_overlay_*.png")
    
    # Method 2 - Heatmaps only
    print("\n3. Method 2 (Heatmaps Only)")
    if eln_method2.exists() and dino_method2.exists():
        eln_files = sorted(eln_method2.glob('*_agg_heatmap.png'))
        for eln_file in tqdm(eln_files, desc="Method 2 Heatmap"):
            dino_file = dino_method2 / eln_file.name
            if dino_file.exists():
                output_file = output_dir / f"method2_heatmap_{eln_file.name}"
                create_comparison_grid(eln_file, dino_file, output_file)
        print(f"✓ Saved to {output_dir}/method2_heatmap_*.png")
    
    # Method 2 - Landmarks
    print("\n4. Method 2 (Landmarks)")
    eln_landmarks = Config.OUTPUT_DIR / 'method2' / 'landmarks'
    dino_landmarks = Config.OUTPUT_DIR / 'dino_method2' / 'landmarks'
    
    if eln_landmarks.exists() and dino_landmarks.exists():
        eln_files = sorted(eln_landmarks.glob('*_landmarks.png'))
        for eln_file in tqdm(eln_files, desc="Method 2 Landmarks"):
            dino_file = dino_landmarks / eln_file.name
            if dino_file.exists():
                output_file = output_dir / f"method2_landmarks_{eln_file.name}"
                create_comparison_grid(eln_file, dino_file, output_file)
        print(f"✓ Saved to {output_dir}/method2_landmarks_*.png")
    
    # Individual heatmaps comparison (for first image, all K heatmaps)
    print("\n5. Individual Heatmaps (K channels)")
    eln_heatmaps = Config.OUTPUT_DIR / 'method2' / 'heatmaps'
    dino_heatmaps = Config.OUTPUT_DIR / 'dino_method2' / 'heatmaps'
    
    if eln_heatmaps.exists() and dino_heatmaps.exists():
        # Get first image's heatmaps
        eln_files = sorted(eln_heatmaps.glob('*_heatmap_k*.png'))
        if eln_files:
            first_image = eln_files[0].stem.rsplit('_heatmap_k', 1)[0]
            for k in range(Config.K):
                eln_file = eln_heatmaps / f"{first_image}_heatmap_k{k}.png"
                dino_file = dino_heatmaps / f"{first_image}_heatmap_k{k}.png"
                if eln_file.exists() and dino_file.exists():
                    output_file = output_dir / f"individual_k{k}_{first_image}.png"
                    create_comparison_grid(eln_file, dino_file, output_file)
            print(f"✓ Saved to {output_dir}/individual_k*_{first_image}.png")
    
    print("\n" + "=" * 60)
    print(f"✓ All comparisons saved to {output_dir}")
    print("=" * 60)


if __name__ == '__main__':
    compare_all_results()