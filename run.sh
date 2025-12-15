# 1. .envファイル作成
cp .env.example .env

# 2. コンテナビルド
podman build -t eln-verify .

# 3. データダウンロード
podman run --rm -v $(pwd):/app eln-verify python src/download_data.py

# 4. 学習
podman run --rm -v $(pwd):/app eln-verify python src/train.py

# 5. 推論
podman run --rm -v $(pwd):/app eln-verify python src/main.py --all