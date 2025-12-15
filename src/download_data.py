"""Download and preprocess STL-10 dataset."""
import sys
from pathlib import Path
from torchvision import datasets, transforms
from PIL import Image
from tqdm import tqdm

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))
from config import Config


def download_stl10():
    """Download STL-10 and convert to grayscale."""
    print("=" * 60)
    print("Downloading STL-10 Dataset")
    print("=" * 60)
    
    # Create output directory
    Config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    # Download STL-10
    print("Downloading STL-10 (unlabeled split)...")
    dataset = datasets.STL10(
        root='./data/raw',
        split='unlabeled',
        download=True
    )
    
    # Prepare transforms
    transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((Config.RESIZE_TO, Config.RESIZE_TO)),
    ])
    
    # Convert and save
    print(f"\nConverting to grayscale and saving to {Config.DATA_DIR}...")
    num_to_save = min(Config.NUM_DOWNLOAD, len(dataset))
    
    for i in tqdm(range(num_to_save), desc="Processing images"):
        img, _ = dataset[i]
        
        # Convert to grayscale and resize
        img_gray = transform(img)
        
        # Save
        output_path = Config.DATA_DIR / f"stl10_{i:05d}.png"
        img_gray.save(output_path)
    
    print(f"\n✓ Successfully saved {num_to_save} images to {Config.DATA_DIR}")
    print(f"✓ Image size: {Config.RESIZE_TO}x{Config.RESIZE_TO}")
    print(f"✓ Format: Grayscale PNG")
    print("=" * 60)


def verify_dataset():
    """Verify downloaded dataset."""
    images = list(Config.DATA_DIR.glob('*.png'))
    
    if len(images) == 0:
        print("⚠ No images found!")
        return False
    
    print(f"\n✓ Found {len(images)} images")
    
    # Check first image
    first_img = Image.open(images[0])
    print(f"✓ Sample image size: {first_img.size}")
    print(f"✓ Sample image mode: {first_img.mode}")
    
    return True


if __name__ == '__main__':
    download_stl10()
    verify_dataset()