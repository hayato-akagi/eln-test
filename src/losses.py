"""Loss functions for ELN training."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class EquivarianceLoss(nn.Module):
    """Equivariance loss for heatmaps."""
    
    def forward(self, heatmaps_orig, heatmaps_transformed, transformation_matrix):
        """
        Args:
            heatmaps_orig: (B, K, H, W) - Heatmaps from original image
            heatmaps_transformed: (B, K, H, W) - Heatmaps from transformed image
            transformation_matrix: (B, 2, 3) - Affine transformation matrix
        
        Returns:
            loss: Scalar loss value
        """
        # Apply transformation to original heatmaps
        grid = F.affine_grid(transformation_matrix, heatmaps_orig.size(), align_corners=True)
        heatmaps_orig_warped = F.grid_sample(heatmaps_orig, grid, align_corners=True)
        
        # MSE between warped original and transformed
        loss = F.mse_loss(heatmaps_orig_warped, heatmaps_transformed)
        
        return loss


class CenterEquivarianceLoss(nn.Module):
    """Equivariance loss for centroid."""
    
    def __init__(self, model):
        super().__init__()
        self.model = model
    
    def forward(self, heatmaps_orig, heatmaps_transformed, transformation_matrix):
        """
        Args:
            heatmaps_orig: (B, K, H, W)
            heatmaps_transformed: (B, K, H, W)
            transformation_matrix: (B, 2, 3)
        
        Returns:
            loss: Scalar loss value
        """
        # Get centroids
        centroid_orig = self.model.get_centroid(heatmaps_orig)  # (B, 2)
        centroid_transformed = self.model.get_centroid(heatmaps_transformed)  # (B, 2)
        
        # Transform original centroid
        # Add homogeneous coordinate
        centroid_orig_h = torch.cat([centroid_orig, torch.ones_like(centroid_orig[:, :1])], dim=1)  # (B, 3)
        
        # Apply transformation: (B, 2, 3) x (B, 3, 1) -> (B, 2, 1)
        centroid_orig_transformed = torch.bmm(
            transformation_matrix, 
            centroid_orig_h.unsqueeze(-1)
        ).squeeze(-1)  # (B, 2)
        
        # MSE loss
        loss = F.mse_loss(centroid_orig_transformed, centroid_transformed)
        
        return loss


class SparsityLoss(nn.Module):
    """Sparsity loss to encourage peaked heatmaps."""
    
    def forward(self, heatmaps):
        """
        Args:
            heatmaps: (B, K, H, W)
        
        Returns:
            loss: Scalar loss value
        """
        # Negative entropy encourages peakedness
        # Higher values = more peaked
        loss = -(heatmaps * torch.log(heatmaps + 1e-8)).sum() / heatmaps.numel()
        
        return -loss  # Minimize negative entropy = maximize entropy reduction


class DiversityLoss(nn.Module):
    """Diversity loss to prevent heatmaps from collapsing to same location."""
    
    def forward(self, heatmaps):
        """
        Args:
            heatmaps: (B, K, H, W)
        
        Returns:
            loss: Scalar loss value
        """
        B, K, H, W = heatmaps.shape
        
        # Flatten spatial dimensions
        heatmaps_flat = heatmaps.view(B, K, -1)  # (B, K, H*W)
        
        # Compute pairwise cosine similarity
        # Normalize
        heatmaps_norm = F.normalize(heatmaps_flat, p=2, dim=-1)  # (B, K, H*W)
        
        # Similarity matrix: (B, K, K)
        similarity = torch.bmm(heatmaps_norm, heatmaps_norm.transpose(1, 2))
        
        # Mask diagonal (self-similarity)
        mask = torch.eye(K, device=heatmaps.device).bool()
        similarity = similarity.masked_fill(mask.unsqueeze(0), 0)
        
        # Penalize high similarity (want low similarity = high diversity)
        loss = similarity.abs().mean()
        
        return loss


class ELNLoss(nn.Module):
    """Combined loss for ELN training."""
    
    def __init__(self, model, mode='full', lambda_eq=1.0, lambda_center=2.0, 
                 lambda_agg=1.5, lambda_sparse=0.1, lambda_div=0.1):
        """
        Args:
            model: ELN model instance
            mode: 'eq_only', 'eq_center', or 'full'
            lambda_*: Loss coefficients
        """
        super().__init__()
        self.model = model
        self.mode = mode
        
        self.lambda_eq = lambda_eq
        self.lambda_center = lambda_center
        self.lambda_agg = lambda_agg
        self.lambda_sparse = lambda_sparse
        self.lambda_div = lambda_div
        
        self.eq_loss = EquivarianceLoss()
        self.center_loss = CenterEquivarianceLoss(model)
        self.sparse_loss = SparsityLoss()
        self.div_loss = DiversityLoss()
    
    def forward(self, heatmaps_orig, heatmaps_transformed, transformation_matrix):
        """
        Args:
            heatmaps_orig: (B, K, H, W)
            heatmaps_transformed: (B, K, H, W)
            transformation_matrix: (B, 2, 3)
        
        Returns:
            total_loss: Scalar
            loss_dict: Dictionary of individual losses
        """
        loss_dict = {}
        
        # Equivariance loss (always included)
        l_eq = self.eq_loss(heatmaps_orig, heatmaps_transformed, transformation_matrix)
        loss_dict['eq'] = l_eq.item()
        total_loss = self.lambda_eq * l_eq
        
        # Center equivariance loss
        if self.mode in ['eq_center', 'full']:
            l_center = self.center_loss(heatmaps_orig, heatmaps_transformed, transformation_matrix)
            loss_dict['center'] = l_center.item()
            total_loss += self.lambda_center * l_center
        
        # Sparsity and diversity (always included)
        l_sparse = self.sparse_loss(heatmaps_orig)
        l_div = self.div_loss(heatmaps_orig)
        loss_dict['sparse'] = l_sparse.item()
        loss_dict['div'] = l_div.item()
        total_loss += self.lambda_sparse * l_sparse + self.lambda_div * l_div
        
        loss_dict['total'] = total_loss.item()
        
        return total_loss, loss_dict