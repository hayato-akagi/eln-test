"""Main execution script."""
import sys
import argparse
from pathlib import Path
import torch

sys.path.append(str(Path(__file__).parent))
from config import Config
from inference import load_model, method1_direct_inference, method2_sliding_window_inference
from inference_dino import load_dino_model, dino_method1_inference, dino_method2_inference


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description='ELN & DINO Heatmap Verification')
    parser.add_argument('--method', type=int, choices=[1, 2], help='Inference method')
    parser.add_argument('--all', action='store_true', help='Run both methods')
    parser.add_argument('--model', type=str, choices=['eln', 'dino', 'both'], default='both',
                       help='Which model to use')
    args = parser.parse_args()
    
    Config.setup_directories()
    Config.print_config()
    device = Config.get_device()
    
    # ELN inference
    if args.model in ['eln', 'both']:
        eln_checkpoint = Config.MODEL_DIR / 'eln_checkpoint.pt'
        if eln_checkpoint.exists():
            print("\n" + "=" * 60)
            print("Running ELN Inference")
            print("=" * 60)
            eln_model = load_model(eln_checkpoint, device)
            
            if args.all or args.method == 1:
                method1_direct_inference(eln_model, device, Config.OUTPUT_DIR)
            if args.all or args.method == 2:
                method2_sliding_window_inference(eln_model, device, Config.OUTPUT_DIR)
        else:
            print(f"⚠ ELN checkpoint not found: {eln_checkpoint}")
    
    # DINO inference
    if args.model in ['dino', 'both']:
        dino_checkpoint = Config.MODEL_DIR / 'dino_checkpoint.pt'
        if dino_checkpoint.exists():
            print("\n" + "=" * 60)
            print("Running DINO Inference")
            print("=" * 60)
            dino_model = load_dino_model(dino_checkpoint, device)
            
            if args.all or args.method == 1:
                dino_method1_inference(dino_model, device, Config.OUTPUT_DIR)
            if args.all or args.method == 2:
                dino_method2_inference(dino_model, device, Config.OUTPUT_DIR)
        else:
            print(f"⚠ DINO checkpoint not found: {dino_checkpoint}")
    
    print("\n" + "=" * 60)
    print("✓ Inference completed!")
    print("=" * 60)


if __name__ == '__main__':
    main()