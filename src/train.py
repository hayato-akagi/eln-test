"""Training script for ELN model."""
import sys
from pathlib import Path
import torch
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))
from config import Config
from model import ELN
from losses import ELNLoss
from dataset import get_dataloader


def plot_training_curves(history, save_path):
    """
    Plot and save training curves.
    
    Args:
        history: Dictionary of loss histories
        save_path: Path to save plot
    """
    plt.figure(figsize=(12, 8))
    
    # Plot total loss
    plt.subplot(2, 2, 1)
    plt.plot(history['total'], label='Total Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Total Loss')
    plt.legend()
    plt.grid(True)
    
    # Plot equivariance loss
    plt.subplot(2, 2, 2)
    plt.plot(history['eq'], label='Equivariance Loss', color='blue')
    if any(v > 0 for v in history['center']):
        plt.plot(history['center'], label='Center Eq Loss', color='red')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Equivariance Losses')
    plt.legend()
    plt.grid(True)
    
    # Plot regularization losses
    plt.subplot(2, 2, 3)
    plt.plot(history['sparse'], label='Sparsity Loss', color='green')
    plt.plot(history['div'], label='Diversity Loss', color='orange')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Regularization Losses')
    plt.legend()
    plt.grid(True)
    
    # Plot all losses together
    plt.subplot(2, 2, 4)
    for key, values in history.items():
        if key != 'total' and any(v > 0 for v in values):
            plt.plot(values, label=key, alpha=0.7)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('All Losses')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    
    print(f"✓ Saved training curves to {save_path}")


def train_eln():
    """Train ELN model."""
    # Setup
    Config.setup_directories()
    Config.print_config()
    device = Config.get_device()
    
    # Set random seed
    torch.manual_seed(Config.RANDOM_SEED)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(Config.RANDOM_SEED)
    
    # Create model
    model = ELN(k_landmarks=Config.K, heatmap_size=Config.HEATMAP_SIZE).to(device)
    print(f"\n✓ Model created with {Config.K} landmarks")
    
    # Multi-GPU support
    if Config.USE_MULTI_GPU and torch.cuda.device_count() > 1:
        print(f"✓ Using {torch.cuda.device_count()} GPUs with DataParallel")
        model = torch.nn.DataParallel(model)
        model_for_loss = model.module  # For loss computation
    else:
        model_for_loss = model
    
    # Create loss
    criterion = ELNLoss(
        model=model_for_loss,
        mode=Config.LOSS_MODE,
        lambda_eq=Config.LAMBDA_EQ,
        lambda_center=Config.LAMBDA_CENTER,
        lambda_agg=Config.LAMBDA_AGG,
        lambda_sparse=Config.LAMBDA_SPARSE,
        lambda_div=Config.LAMBDA_DIV
    )
    print(f"✓ Loss mode: {Config.LOSS_MODE}")
    
    # Create optimizer
    optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=Config.EPOCHS)
    
    # Mixed precision training
    scaler = None
    if Config.USE_AMP and device.type == 'cuda':
        scaler = torch.cuda.amp.GradScaler()
        print("✓ Mixed precision training (AMP) enabled")
    
    # Create dataloader
    use_pin_memory = device.type == 'cuda'
    dataloader = get_dataloader(
        image_dir=Config.DATA_DIR,
        batch_size=Config.BATCH_SIZE,
        num_images=Config.NUM_TRAIN_IMAGES,
        shuffle=True,
        num_workers=Config.NUM_WORKERS,
        pin_memory=use_pin_memory
    )
    print(f"✓ Dataloader created with {len(dataloader)} batches")
    print(f"  - Workers: {Config.NUM_WORKERS}")
    print(f"  - Pin memory: {use_pin_memory}")
    
    # Initialize history
    history = {
        'total': [],
        'eq': [],
        'center': [],
        'sparse': [],
        'div': []
    }
    
    # Training loop
    print("\n" + "=" * 60)
    print("Starting Training")
    print("=" * 60)
    
    for epoch in range(Config.EPOCHS):
        model.train()
        epoch_losses = {
            'total': 0.0,
            'eq': 0.0,
            'center': 0.0,
            'sparse': 0.0,
            'div': 0.0
        }
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{Config.EPOCHS}")
        for batch_idx, (img_orig, img_transformed, transform_matrix) in enumerate(pbar):
            # Move to device
            img_orig = img_orig.to(device)
            img_transformed = img_transformed.to(device)
            transform_matrix = transform_matrix.to(device)
            
            # Forward pass with optional AMP
            if scaler is not None:
                with torch.cuda.amp.autocast():
                    heatmaps_orig = model(img_orig)
                    heatmaps_transformed = model(img_transformed)
                    loss, loss_dict = criterion(heatmaps_orig, heatmaps_transformed, transform_matrix)
                
                # Backward pass with AMP
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                # Standard forward pass
                heatmaps_orig = model(img_orig)
                heatmaps_transformed = model(img_transformed)
                loss, loss_dict = criterion(heatmaps_orig, heatmaps_transformed, transform_matrix)
                
                # Standard backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            
            # Accumulate losses
            for key in epoch_losses.keys():
                if key in loss_dict:
                    epoch_losses[key] += loss_dict[key]
            
            # Update progress bar
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
            
            # GPU memory logging (every 10 batches)
            if device.type == 'cuda' and batch_idx % 10 == 0:
                mem_allocated = torch.cuda.memory_allocated() / 1e9
                mem_reserved = torch.cuda.memory_reserved() / 1e9
                pbar.set_postfix({
                    'loss': f"{loss.item():.4f}",
                    'mem': f"{mem_allocated:.2f}GB"
                })
        
        # Average losses
        for key in epoch_losses.keys():
            epoch_losses[key] /= len(dataloader)
            history[key].append(epoch_losses[key])
        
        # Print epoch summary
        print(f"\nEpoch {epoch+1}/{Config.EPOCHS}:")
        print(f"  Total Loss: {epoch_losses['total']:.4f}")
        if 'eq' in epoch_losses:
            print(f"  Eq Loss: {epoch_losses['eq']:.4f}")
        if 'center' in epoch_losses and epoch_losses['center'] > 0:
            print(f"  Center Loss: {epoch_losses['center']:.4f}")
        print(f"  Sparse Loss: {epoch_losses['sparse']:.4f}")
        print(f"  Div Loss: {epoch_losses['div']:.4f}")
        
        if device.type == 'cuda':
            print(f"  GPU Memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
            torch.cuda.reset_peak_memory_stats()
        
        # Step scheduler
        scheduler.step()
        
        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            checkpoint_path = Config.MODEL_DIR / f"eln_epoch_{epoch+1}.pt"
            save_dict = {
                'epoch': epoch,
                'model_state_dict': model.module.state_dict() if Config.USE_MULTI_GPU else model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': epoch_losses['total'],
                'history': history,
            }
            if scaler is not None:
                save_dict['scaler_state_dict'] = scaler.state_dict()
            
            torch.save(save_dict, checkpoint_path)
            print(f"  ✓ Saved checkpoint to {checkpoint_path}")
    
    # Save final model
    final_path = Config.MODEL_DIR / "eln_checkpoint.pt"
    save_dict = {
        'epoch': Config.EPOCHS,
        'model_state_dict': model.module.state_dict() if Config.USE_MULTI_GPU else model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': epoch_losses['total'],
        'history': history,
    }
    if scaler is not None:
        save_dict['scaler_state_dict'] = scaler.state_dict()
    
    torch.save(save_dict, final_path)
    
    # Plot and save training curves
    curve_path = Config.OUTPUT_DIR / "training_curves.png"
    plot_training_curves(history, curve_path)
    
    print("\n" + "=" * 60)
    print(f"✓ Training completed!")
    print(f"✓ Final model saved to {final_path}")
    print(f"✓ Training curves saved to {curve_path}")
    print("=" * 60)


if __name__ == '__main__':
    train_eln()