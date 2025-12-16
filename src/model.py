"""ELN (Equivariant Landmark Networks) model definition."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Convolutional block with BN and ReLU."""
    
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class ELN(nn.Module):
    """
    Equivariant Landmark Networks (ELN) for unsupervised landmark detection.
    
    Reference:
        Thewlis et al. "Unsupervised Learning of Landmarks by Descriptor Vector Exchange"
        ICCV 2019
    """
    
    def __init__(self, k_landmarks=8, heatmap_size=128):
        super().__init__()
        self.k = k_landmarks
        self.heatmap_size = heatmap_size
        
        # Encoder
        self.enc1 = ConvBlock(1, 32)
        self.enc2 = ConvBlock(32, 64)
        self.enc3 = ConvBlock(64, 128)
        self.enc4 = ConvBlock(128, 256)
        
        # Decoder
        self.dec4 = ConvBlock(256, 128)
        self.dec3 = ConvBlock(128 + 128, 64)
        self.dec2 = ConvBlock(64 + 64, 32)
        self.dec1 = ConvBlock(32 + 32, 32)
        
        # Output heatmaps (K landmark heatmaps)
        self.output = nn.Conv2d(32, k_landmarks, kernel_size=1)
        
        # Pooling
        self.pool = nn.MaxPool2d(2, 2)
    
    def forward(self, x):
        """
        Forward pass to generate landmark heatmaps.
        
        Args:
            x: (B, 1, H, W) - Input grayscale image
        
        Returns:
            heatmaps: (B, K, H_out, W_out) - K landmark heatmaps
        """
        # Encoder with skip connections
        e1 = self.enc1(x)           # (B, 32, H, W)
        e2 = self.enc2(self.pool(e1))    # (B, 64, H/2, W/2)
        e3 = self.enc3(self.pool(e2))    # (B, 128, H/4, W/4)
        e4 = self.enc4(self.pool(e3))    # (B, 256, H/8, W/8)
        
        # Decoder with skip connections and size matching
        d4 = self.dec4(e4)  # (B, 128, H/8, W/8)
        
        # Upsample and match size
        d4_up = F.interpolate(d4, size=e3.shape[2:], mode='bilinear', align_corners=True)
        d3 = self.dec3(torch.cat([d4_up, e3], dim=1))  # (B, 64, H/4, W/4)
        
        d3_up = F.interpolate(d3, size=e2.shape[2:], mode='bilinear', align_corners=True)
        d2 = self.dec2(torch.cat([d3_up, e2], dim=1))  # (B, 32, H/2, W/2)
        
        d2_up = F.interpolate(d2, size=e1.shape[2:], mode='bilinear', align_corners=True)
        d1 = self.dec1(torch.cat([d2_up, e1], dim=1))  # (B, 32, H, W)
        
        # Output landmark heatmaps
        heatmaps = self.output(d1)       # (B, K, H, W)
        
        # Resize to target heatmap size
        if heatmaps.shape[-1] != self.heatmap_size:
            heatmaps = F.interpolate(heatmaps, size=(self.heatmap_size, self.heatmap_size),
                                    mode='bilinear', align_corners=True)
        
        # Apply sigmoid for [0, 1] range
        heatmaps = torch.sigmoid(heatmaps)
        
        return heatmaps
    
    def spatial_softmax(self, heatmaps):
        """
        Extract landmark coordinates from heatmaps using spatial softmax.
        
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
        Compute centroid from landmark heatmaps.
        
        Args:
            heatmaps: (B, K, H, W)
        
        Returns:
            centroid: (B, 2) - (x, y) centroid coordinates
        """
        landmarks = self.spatial_softmax(heatmaps)  # (B, K, 2)
        centroid = landmarks.mean(dim=1)  # (B, 2)
        return centroid