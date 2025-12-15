# .env設定
DEVICE=auto
USE_AMP=true
USE_MULTI_GPU=true   # DataParallel有効
NUM_WORKERS=8        # より多くのワーカー

# 実行
podman run --rm --gpus all -v $(pwd):/app eln-verify python src/train.py