# .envはそのまま
DEVICE=auto
USE_AMP=false
USE_MULTI_GPU=false
NUM_WORKERS=0

# 実行
podman run --rm -v $(pwd):/app eln-verify python src/train.py