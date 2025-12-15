"""Main execution script."""
import sys
import argparse
from pathlib import Path
import torch

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))
from config import Config
from inference import load_model, method1_direct_inference, method2_sliding_window_inference


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description='ELN Heatmap Verification')
    parser.add_argument('--method', type=int, choices=[1, 2], help='Inference method (1 or 2)')
    parser.add_argument('--all', action='store_true', help='Run both methods')
    args = parser.parse_args()
    
    # Setup
    Config.setup_directories()
    Config.print_config()
    device = Config.get_device()
    
    # Load model
    checkpoint_path = Config.MODEL_DIR / 'eln_checkpoint.pt'
    if not checkpoint_path.exists():
        print(f"✗ Model checkpoint not found at {checkpoint_path}")
        print("  Please run training first: python src/train.py")
        return
    
    model = load_model(checkpoint_path, device)
    
    # Run inference
    if args.all or args.method == 1:
        method1_direct_inference(model, device, Config.OUTPUT_DIR)
    
    if args.all or args.method == 2:
        method2_sliding_window_inference(model, device, Config.OUTPUT_DIR)
    
    print("\n" + "=" * 60)
    print("✓ Inference completed!")
    print(f"✓ Results saved to {Config.OUTPUT_DIR}")
    print("=" * 60)


if __name__ == '__main__':
    main()