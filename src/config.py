"""Configuration management using environment variables."""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file
load_dotenv()


class Config:
    """Global configuration."""
    
    # Data Download
    DATASET = os.getenv('DATASET', 'stl10')
    NUM_DOWNLOAD = int(os.getenv('NUM_DOWNLOAD', '1000'))
    RESIZE_TO = int(os.getenv('RESIZE_TO', '512'))
    DATA_DIR = Path(os.getenv('DATA_DIR', './data/images'))
    
    # Model
    K = int(os.getenv('K', '8'))
    HEATMAP_SIZE = int(os.getenv('HEATMAP_SIZE', '128'))
    
    # DINO Settings
    DINO_MODEL = os.getenv('DINO_MODEL', 'dinov2_vits14')
    DINO_PRETRAINED = os.getenv('DINO_PRETRAINED', 'true').lower() == 'true'
    
    # Training
    NUM_TRAIN_IMAGES = int(os.getenv('NUM_TRAIN_IMAGES', '500'))
    EPOCHS = int(os.getenv('EPOCHS', '100'))
    BATCH_SIZE = int(os.getenv('BATCH_SIZE', '8'))
    LEARNING_RATE = float(os.getenv('LEARNING_RATE', '0.001'))
    
    # Loss mode
    LOSS_MODE = os.getenv('LOSS_MODE', 'full')
    
    # Loss coefficients
    LAMBDA_EQ = float(os.getenv('LAMBDA_EQ', '1.0'))
    LAMBDA_CENTER = float(os.getenv('LAMBDA_CENTER', '2.0'))
    LAMBDA_AGG = float(os.getenv('LAMBDA_AGG', '1.5'))
    LAMBDA_SPARSE = float(os.getenv('LAMBDA_SPARSE', '0.1'))
    LAMBDA_DIV = float(os.getenv('LAMBDA_DIV', '0.1'))
    
    # GPU settings
    DEVICE = os.getenv('DEVICE', 'auto')
    USE_AMP = os.getenv('USE_AMP', 'false').lower() == 'true'
    USE_MULTI_GPU = os.getenv('USE_MULTI_GPU', 'false').lower() == 'true'
    NUM_WORKERS = int(os.getenv('NUM_WORKERS', '4'))
    
    # Sliding window
    CROP_SIZE = int(os.getenv('CROP_SIZE', '350'))
    STRIDE = int(os.getenv('STRIDE', '50'))
    
    # Visualization
    MARK_RADIUS = int(os.getenv('MARK_RADIUS', '5'))
    MARK_THICKNESS = int(os.getenv('MARK_THICKNESS', '2'))
    NUM_INFERENCE_SAMPLES = int(os.getenv('NUM_INFERENCE_SAMPLES', '10'))
    
    # Output
    OUTPUT_DIR = Path(os.getenv('OUTPUT_DIR', './outputs'))
    MODEL_DIR = Path(os.getenv('MODEL_DIR', './models'))
    
    # Other
    RANDOM_SEED = int(os.getenv('RANDOM_SEED', '42'))
    
    @classmethod
    def get_device(cls):
        """Get computation device."""
        import torch
        if cls.DEVICE == 'auto':
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            device = torch.device(cls.DEVICE)
        
        # Auto-adjust settings for CPU
        if device.type == 'cpu':
            cls.USE_AMP = False
            cls.USE_MULTI_GPU = False
            if cls.NUM_WORKERS > 0:
                cls.NUM_WORKERS = 0
        
        return device
    
    @classmethod
    def is_gpu_available(cls):
        """Check if GPU is available."""
        import torch
        return torch.cuda.is_available()
    
    @classmethod
    def get_gpu_info(cls):
        """Get GPU information."""
        import torch
        if not torch.cuda.is_available():
            return "No GPU available"
        
        info = []
        info.append(f"GPU Count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            info.append(f"GPU {i}: {torch.cuda.get_device_name(i)}")
            info.append(f"  Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB")
        
        return "\n".join(info)
    
    @classmethod
    def setup_directories(cls):
        """Create necessary directories."""
        cls.DATA_DIR.mkdir(parents=True, exist_ok=True)
        cls.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        cls.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        (cls.OUTPUT_DIR / 'method1').mkdir(exist_ok=True)
        (cls.OUTPUT_DIR / 'method2' / 'heatmaps').mkdir(parents=True, exist_ok=True)
        (cls.OUTPUT_DIR / 'method2' / 'aggregated').mkdir(parents=True, exist_ok=True)
        (cls.OUTPUT_DIR / 'method2' / 'landmarks').mkdir(parents=True, exist_ok=True)
        (cls.OUTPUT_DIR / 'dino_method1').mkdir(exist_ok=True)
        (cls.OUTPUT_DIR / 'dino_method2' / 'heatmaps').mkdir(parents=True, exist_ok=True)
        (cls.OUTPUT_DIR / 'dino_method2' / 'aggregated').mkdir(parents=True, exist_ok=True)
        (cls.OUTPUT_DIR / 'dino_method2' / 'landmarks').mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def print_config(cls):
        """Print current configuration."""
        device = cls.get_device()
        
        print("=" * 60)
        print("Configuration")
        print("=" * 60)
        print(f"Dataset: {cls.DATASET}")
        print(f"Image size: {cls.RESIZE_TO}x{cls.RESIZE_TO}")
        print(f"K landmarks: {cls.K}")
        print(f"Heatmap size: {cls.HEATMAP_SIZE}x{cls.HEATMAP_SIZE}")
        print(f"DINO Model: {cls.DINO_MODEL}")
        print(f"Loss mode: {cls.LOSS_MODE}")
        print(f"Epochs: {cls.EPOCHS}")
        print(f"Batch size: {cls.BATCH_SIZE}")
        print(f"Device: {device}")
        
        if device.type == 'cuda':
            print("\n" + cls.get_gpu_info())
            print(f"\nMixed Precision (AMP): {cls.USE_AMP}")
            print(f"Multi-GPU: {cls.USE_MULTI_GPU}")
            print(f"DataLoader Workers: {cls.NUM_WORKERS}")
        else:
            print("\nRunning on CPU (no GPU available)")
            print(f"DataLoader Workers: {cls.NUM_WORKERS}")
        
        print("=" * 60)