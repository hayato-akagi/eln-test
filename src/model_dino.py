"""DINO-based landmark detection model."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DINOLandmarkDetector(nn.Module):
    """DINO backbone + lightweight decoder for landmark detection."""
    
    def __init__(self, k_landmarks=8, heatmap_size=128, model_name='dinov2_vits14', pretrained=True):
        """
        Args:
            k_landmarks: Number of landmarks to detect
            heatmap_size: Output heatmap resolution
            model_name: DINOv2 model variant
            pretrained: Use pretrained weights
        """
        super().__init__()
        self.k = k_landmarks
        self.heatmap_size = heatmap_size
        self.patch_size = 14  # DINOv2 patch size
        
        # Load DINOv2 backbone
        print(f"Loading {model_name}...")
        self.backbone = torch.hub.load('facebookresearch/dinov2', model_name, pretrained=pretrained)
        
        # Freeze backbone
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        # Get feature dimension
        if 'vits' in model_name:
            self.feat_dim = 384
        elif 'vitb' in model_name:
            self.feat_dim = 768
        elif 'vitl' in model_name:
            self.feat_dim = 1024
        else:
            self.feat_dim = 384
        
        # Lightweight decoder
        self.decoder = nn.Sequential(
            nn.Conv2d(self.feat_dim, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(64, k_landmarks, kernel_size=1)
        )
    
    def _resize_to_patch_multiple(self, x):
        """
        Resize image to be multiple of patch size.
        
        Args:
            x: (B, C, H, W)
        
        Returns:
            x_resized: (B, C, H', W') where H' and W' are multiples of patch_size
            original_size: (H, W) for later restoration
        """
        B, C, H, W = x.shape
        original_size = (H, W)
        
        # Calculate target size (nearest multiple of patch_size that's >= original size)
        target_H = ((H + self.patch_size - 1) // self.patch_size) * self.patch_size
        target_W = ((W + self.patch_size - 1) // self.patch_size) * self.patch_size
        
        if H != target_H or W != target_W:
            x = F.interpolate(x, size=(target_H, target_W), mode='bilinear', align_corners=True)
        
        return x, original_size
    
    def forward(self, x):
        """
        Args:
            x: (B, 1, H, W) - Grayscale image
        
        Returns:
            heatmaps: (B, K, heatmap_size, heatmap_size)
        """
        B, _, H_orig, W_orig = x.shape
        
        # Convert grayscale to RGB
        x = x.repeat(1, 3, 1, 1)  # (B, 3, H, W)
        
        # Resize to patch-size multiple
        x, original_size = self._resize_to_patch_multiple(x)
        B, _, H, W = x.shape
        
        # Extract features with DINOv2
        with torch.no_grad():
            features = self.backbone.forward_features(x)
            # Get patch tokens
            patch_features = features['x_norm_patchtokens']  # (B, N, D)
        
        # Reshape to spatial feature map
        feat_h = H // self.patch_size
        feat_w = W // self.patch_size
        
        # (B, N, D) -> (B, D, H', W')
        features_2d = patch_features.transpose(1, 2).view(B, self.feat_dim, feat_h, feat_w)
        
        # Decode to heatmaps
        heatmaps = self.decoder(features_2d)  # (B, K, H'', W'')
        
        # Resize to target heatmap size
        heatmaps = F.interpolate(heatmaps, size=(self.heatmap_size, self.heatmap_size),
                                mode='bilinear', align_corners=True)
        
        # Apply sigmoid for [0, 1] range
        heatmaps = torch.sigmoid(heatmaps)
        
        return heatmaps
    
    def spatial_softmax(self, heatmaps):
        """
        Extract landmark coordinates from heatmaps using spatial softmax.
        Same as ELN for compatibility.
        
        Args:
            heatmaps: (B, K, H, W)
        
        Returns:
            landmarks: (B, K, 2) - (x, y) coordinates for each landmark
        """
        B, K, H, W = heatmaps.shape
        
        # Flatten spatial dimensions
        heatmaps_flat = heatmaps.view(B, K, -1)  # (B, K, H*W)
        
        # Softmax over spatial dimension
        weights = F.softmax(heatmaps_flat, dim=-1)  # (B, K, H*W)
        
        # Create coordinate grids
        y_coords = torch.arange(H, dtype=torch.float32, device=heatmaps.device)
        x_coords = torch.arange(W, dtype=torch.float32, device=heatmaps.device)
        yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')
        
        # Flatten grids
        yy_flat = yy.reshape(-1)  # (H*W,)
        xx_flat = xx.reshape(-1)  # (H*W,)
        
        # Weighted average
        landmarks_y = (weights * yy_flat.view(1, 1, -1)).sum(dim=-1)  # (B, K)
        landmarks_x = (weights * xx_flat.view(1, 1, -1)).sum(dim=-1)  # (B, K)
        
        # Stack to (B, K, 2)
        landmarks = torch.stack([landmarks_x, landmarks_y], dim=-1)
        
        return landmarks
    
    def get_centroid(self, heatmaps):
        """
        Compute centroid from heatmaps.
        Same as ELN for compatibility.
        
        Args:
            heatmaps: (B, K, H, W)
        
        Returns:
            centroid: (B, 2) - (x, y) centroid coordinates
        """
        landmarks = self.spatial_softmax(heatmaps)  # (B, K, 2)
        centroid = landmarks.mean(dim=1)  # (B, 2)
        return centroid