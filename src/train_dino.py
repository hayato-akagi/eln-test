"""Training script for DINO-based model."""
import sys
from pathlib import Path
import torch
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt

sys.path.append(str(Path(__file__).parent))
from config import Config
from model_dino import DINOLandmarkDetector
from losses import ELNLoss
from dataset import get_dataloader


def plot_training_curves(history, save_path):
    """Plot and save training curves."""
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    plt.plot(history['total'], label='Total Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Total Loss')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(2, 2, 2)
    plt.plot(history['eq'], label='Equivariance Loss', color='blue')
    if any(v > 0 for v in history['center']):
        plt.plot(history['center'], label='Center Eq Loss', color='red')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Equivariance Losses')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(2, 2, 3)
    plt.plot(history['sparse'], label='Sparsity Loss', color='green')
    plt.plot(history['div'], label='Diversity Loss', color='orange')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Regularization Losses')
    plt.legend()
    plt.grid(True)
    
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


def train_dino():
    """Train DINO-based model."""
    Config.setup_directories()
    Config.print_config()
    device = Config.get_device()
    
    torch.manual_seed(Config.RANDOM_SEED)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(Config.RANDOM_SEED)
    
    # Create model
    print("\nLoading DINOv2 model...")
    model = DINOLandmarkDetector(
        k_landmarks=Config.K,
        heatmap_size=Config.HEATMAP_SIZE,
        model_name=Config.DINO_MODEL,
        pretrained=Config.DINO_PRETRAINED
    ).to(device)
    print(f"✓ DINO model created with {Config.K} landmarks")
    print(f"✓ Backbone: {Config.DINO_MODEL}")
    
    # Multi-GPU
    if Config.USE_MULTI_GPU and torch.cuda.device_count() > 1:
        print(f"✓ Using {torch.cuda.device_count()} GPUs")
        model = torch.nn.DataParallel(model)
        model_for_loss = model.module
    else:
        model_for_loss = model
    
    # Loss
    criterion = ELNLoss(
        model=model_for_loss,
        mode=Config.LOSS_MODE,
        lambda_eq=Config.LAMBDA_EQ,
        lambda_center=Config.LAMBDA_CENTER,
        lambda_agg=Config.LAMBDA_AGG,
        lambda_sparse=Config.LAMBDA_SPARSE,
        lambda_div=Config.LAMBDA_DIV
    )
    
    # Optimizer (only train decoder)
    optimizer = optim.Adam(model_for_loss.decoder.parameters(), lr=Config.LEARNING_RATE)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=Config.EPOCHS)
    
    # AMP
    scaler = None
    if Config.USE_AMP and device.type == 'cuda':
        scaler = torch.cuda.amp.GradScaler()
    
    # Dataloader
    use_pin_memory = device.type == 'cuda'
    dataloader = get_dataloader(
        image_dir=Config.DATA_DIR,
        batch_size=Config.BATCH_SIZE,
        num_images=Config.NUM_TRAIN_IMAGES,
        shuffle=True,
        num_workers=Config.NUM_WORKERS,
        pin_memory=use_pin_memory
    )
    
    history = {'total': [], 'eq': [], 'center': [], 'sparse': [], 'div': []}
    
    print("\n" + "=" * 60)
    print("Starting DINO Training")
    print("=" * 60)
    
    for epoch in range(Config.EPOCHS):
        model.train()
        epoch_losses = {'total': 0.0, 'eq': 0.0, 'center': 0.0, 'sparse': 0.0, 'div': 0.0}
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{Config.EPOCHS}")
        for img_orig, img_transformed, transform_matrix in pbar:
            img_orig = img_orig.to(device)
            img_transformed = img_transformed.to(device)
            transform_matrix = transform_matrix.to(device)
            
            if scaler is not None:
                with torch.cuda.amp.autocast():
                    heatmaps_orig = model(img_orig)
                    heatmaps_transformed = model(img_transformed)
                    loss, loss_dict = criterion(heatmaps_orig, heatmaps_transformed, transform_matrix)
                
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                heatmaps_orig = model(img_orig)
                heatmaps_transformed = model(img_transformed)
                loss, loss_dict = criterion(heatmaps_orig, heatmaps_transformed, transform_matrix)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            
            for key in epoch_losses.keys():
                if key in loss_dict:
                    epoch_losses[key] += loss_dict[key]
            
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
        
        for key in epoch_losses.keys():
            epoch_losses[key] /= len(dataloader)
            history[key].append(epoch_losses[key])
        
        print(f"\nEpoch {epoch+1}/{Config.EPOCHS}: Total={epoch_losses['total']:.4f}")
        
        scheduler.step()
        
        if (epoch + 1) % 10 == 0:
            checkpoint_path = Config.MODEL_DIR / f"dino_epoch_{epoch+1}.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.module.state_dict() if Config.USE_MULTI_GPU else model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'history': history,
            }, checkpoint_path)
    
    final_path = Config.MODEL_DIR / "dino_checkpoint.pt"
    torch.save({
        'epoch': Config.EPOCHS,
        'model_state_dict': model.module.state_dict() if Config.USE_MULTI_GPU else model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'history': history,
    }, final_path)
    
    curve_path = Config.OUTPUT_DIR / "dino_training_curves.png"
    plot_training_curves(history, curve_path)
    
    print(f"\n✓ DINO training completed!")
    print(f"✓ Model saved to {final_path}")


if __name__ == '__main__':
    train_dino()