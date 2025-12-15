"""Dataset and data loading utilities."""
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from pathlib import Path
import random


class GrayscaleImageDataset(Dataset):
    """Dataset for grayscale images."""
    
    def __init__(self, image_dir, image_size=512, augment=True):
        """
        Args:
            image_dir: Path to image directory
            image_size: Image size (assumes square)
            augment: Whether to apply augmentation
        """
        self.image_dir = Path(image_dir)
        self.image_size = image_size
        self.augment = augment
        
        # Get all image files
        self.image_paths = sorted(list(self.image_dir.glob('*.png')) + 
                                 list(self.image_dir.glob('*.jpg')) +
                                 list(self.image_dir.glob('*.tiff')))
        
        if len(self.image_paths) == 0:
            raise ValueError(f"No images found in {image_dir}")
        
        print(f"Found {len(self.image_paths)} images in {image_dir}")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        """
        Returns:
            img: (1, H, W) tensor
            img_transformed: (1, H, W) tensor
            transformation_matrix: (2, 3) affine matrix
        """
        # Load image
        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert('L')  # Grayscale
        
        # Resize
        img = TF.resize(img, (self.image_size, self.image_size))
        
        # Convert to tensor
        img = TF.to_tensor(img)  # (1, H, W)
        
        if self.augment:
            # Apply random transformation
            img_transformed, transform_matrix = self._apply_random_transform(img)
        else:
            img_transformed = img.clone()
            transform_matrix = torch.eye(2, 3)
        
        return img, img_transformed, transform_matrix
    
    def _apply_random_transform(self, img):
        """
        Apply random affine transformation.
        
        Returns:
            img_transformed: Transformed image
            transform_matrix: (2, 3) affine matrix
        """
        # Random rotation
        angle = random.uniform(-180, 180)
        
        # Random translation
        translate = (random.uniform(-0.1, 0.1), random.uniform(-0.1, 0.1))
        
        # Random scale
        scale = random.uniform(0.9, 1.1)
        
        # Apply transformation
        img_transformed = TF.affine(
            img,
            angle=angle,
            translate=[int(t * self.image_size) for t in translate],
            scale=scale,
            shear=0
        )
        
        # Compute transformation matrix
        transform_matrix = self._get_affine_matrix(angle, translate, scale)
        
        return img_transformed, transform_matrix
    
    def _get_affine_matrix(self, angle, translate, scale):
        """
        Compute affine transformation matrix.
        
        Returns:
            matrix: (2, 3) tensor
        """
        import math
        
        # Convert angle to radians
        angle_rad = math.radians(angle)
        
        # Rotation matrix
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)
        
        # Affine matrix: [a, b, tx; c, d, ty]
        # Rotation + scale
        a = scale * cos_a
        b = -scale * sin_a
        c = scale * sin_a
        d = scale * cos_a
        
        # Translation (normalized to [-1, 1])
        tx = translate[0] * 2
        ty = translate[1] * 2
        
        matrix = torch.tensor([
            [a, b, tx],
            [c, d, ty]
        ], dtype=torch.float32)
        
        return matrix


def get_dataloader(image_dir, batch_size=8, num_images=-1, shuffle=True, 
                   num_workers=0, pin_memory=False):
    """
    Create dataloader for training.
    
    Args:
        image_dir: Path to image directory
        batch_size: Batch size
        num_images: Number of images to use (-1 for all)
        shuffle: Whether to shuffle
        num_workers: Number of worker processes
        pin_memory: Whether to use pinned memory (GPU only)
    
    Returns:
        dataloader: DataLoader instance
    """
    from config import Config
    
    dataset = GrayscaleImageDataset(image_dir, image_size=Config.RESIZE_TO, augment=True)
    
    # Limit number of images if specified
    if num_images > 0 and num_images < len(dataset):
        indices = list(range(num_images))
        dataset = torch.utils.data.Subset(dataset, indices)
        print(f"Using {num_images} images for training")
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    return dataloader