# Equivariant Landmark Networks (ELN) & DINO Verification Project

少量ラベルデータで高精度・高ロバストな重心推定手法の検証プロジェクト。  
ELN（Equivariant Landmark Networks）とDINOv2の2つの自己教師あり学習手法を比較します。

---

## 🎯 研究目的

従来の特徴点ベース手法の課題（ノイズに弱い、パラメータ調整が困難）を解決するため、以下を実現：

1. **データ効率**：1枚の画像から多数の訓練サンプルを生成
2. **ノイズ耐性**：スライディングパッチ集約による平均化効果
3. **幾何学的頑健性**：中心等変性損失による回転・平行移動への完全対応
4. **手法比較**：ルールベース vs ELN vs DINO

---

## 📊 実験構成

| ID | 手法名 | 説明 | 位置づけ |
|---|---|---|---|
| **A** | ルールベース | Canny/Harris/ORB/Hough → 重心 | 従来ベースライン |
| **B** | ELN | 等変性損失のみの自己教師学習 | 提案手法（軽量） |
| **C** | DINO | DINOv2 + 軽量デコーダ | 提案手法（事前学習活用） |

### **推論方法**

- **Method 1**: 画像全体を直接推論
- **Method 2**: スライディングウィンドウでヒートマップ集約（ノイズ耐性向上）

---

## 🏗️ プロジェクト構成
```
eln-dino-verification/
├── Dockerfile
├── .env                       # 設定ファイル
├── .env.example               # 設定テンプレート
├── .gitignore
├── requirements.txt
├── README.md
│
├── data/
│   └── images/                # グレースケール画像（自動生成）
│
├── src/
│   ├── config.py              # 設定管理
│   ├── download_data.py       # データダウンロード
│   │
│   ├── model.py               # ELNモデル
│   ├── model_dino.py          # DINOモデル
│   ├── losses.py              # 損失関数
│   ├── dataset.py             # データローダー
│   │
│   ├── train.py               # ELN学習
│   ├── train_dino.py          # DINO学習
│   │
│   ├── inference.py           # ELN推論
│   ├── inference_dino.py      # DINO推論
│   ├── visualize.py           # 可視化ユーティリティ
│   │
│   ├── compare_heatmaps.py    # ELN vs DINO比較
│   └── main.py                # 統合実行
│
├── models/                    # 学習済みモデル
│   ├── eln_checkpoint.pt
│   └── dino_checkpoint.pt
│
└── outputs/                   # 実験結果
    ├── method1/               # ELN Method 1
    ├── method2/               # ELN Method 2
    ├── dino_method1/          # DINO Method 1
    ├── dino_method2/          # DINO Method 2
    ├── comparisons/           # ELN vs DINO比較画像
    ├── training_curves.png
    └── dino_training_curves.png
```

---

## 🚀 クイックスタート

### **1. 環境構築**
```bash
# リポジトリをクローン
git clone <your-repo-url>
cd eln-dino-verification

# 設定ファイル作成
cp .env.example .env

# 必要に応じて .env を編集
nano .env
```

### **2. コンテナビルド**
```bash
# Podman使用
podman build -t eln-verify .

# または Docker使用
docker build -t eln-verify .
```

### **3. データダウンロード**
```bash
# STL-10データセットを自動ダウンロード・前処理
podman run --rm -v $(pwd):/app eln-verify python src/download_data.py

# 結果: data/images/ にグレースケール画像が保存される
```

### **4. モデル学習**
```bash
# ELN学習（CPU）
podman run --rm -v $(pwd):/app eln-verify python src/train.py

# ELN学習（GPU推奨）
podman run --rm -v $(pwd):/app --gpus all eln-verify python src/train.py

# DINO学習（GPU推奨）
podman run --rm -v $(pwd):/app --gpus all eln-verify python src/train_dino.py
```

**学習時間の目安**：
- ELN: ~1-2時間（GPU）、~8-10時間（CPU）
- DINO: ~2-3時間（GPU）、非推奨（CPU）

### **5. 推論実行**
```bash
# ELNのみ（Method 1 + 2）
podman run --rm -v $(pwd):/app --gpus all \
  eln-verify python src/main.py --all --model eln

# DINOのみ（Method 1 + 2）
podman run --rm -v $(pwd):/app --gpus all \
  eln-verify python src/main.py --all --model dino

# 両方実行（推奨）
podman run --rm -v $(pwd):/app --gpus all \
  eln-verify python src/main.py --all --model both
```

### **6. 比較画像生成（オプション）**
```bash
# ELN vs DINO の横並び比較画像を生成
podman run --rm -v $(pwd):/app eln-verify python src/compare_heatmaps.py
```

---

## ⚙️ 設定項目（.env）

### **基本設定**
```bash
# データセット
DATASET=stl10
NUM_DOWNLOAD=1000          # ダウンロード枚数
RESIZE_TO=518              # 画像サイズ（14の倍数推奨）
DATA_DIR=./data/images

# モデル
K=8                        # ランドマーク数
HEATMAP_SIZE=128           # ヒートマップ解像度

# DINO設定
DINO_MODEL=dinov2_vits14   # dinov2_vits14 | dinov2_vitb14 | dinov2_vitl14
DINO_PRETRAINED=true
```

### **学習設定**
```bash
NUM_TRAIN_IMAGES=500       # 学習画像数（-1で全て）
EPOCHS=100
BATCH_SIZE=8
LEARNING_RATE=0.001

# 損失関数モード
LOSS_MODE=full             # eq_only | eq_center | full

# 損失係数
LAMBDA_EQ=1.0
LAMBDA_CENTER=2.0          # 中心等変性（重要）
LAMBDA_AGG=1.5
LAMBDA_SPARSE=0.1
LAMBDA_DIV=0.1
```

### **GPU設定**
```bash
DEVICE=auto                # auto | cuda | cpu
USE_AMP=false              # 混合精度学習（GPU時true推奨）
USE_MULTI_GPU=false        # マルチGPU使用
NUM_WORKERS=4              # DataLoaderワーカー数
```

### **推論設定**
```bash
# スライディングウィンドウ（Method 2）
CROP_SIZE=350
STRIDE=50

# 可視化
MARK_RADIUS=5
MARK_THICKNESS=2
NUM_INFERENCE_SAMPLES=10   # 推論する画像数
```

---

## 📈 出力ファイル

### **学習結果**
```
models/
├── eln_checkpoint.pt           # ELN最終モデル
├── eln_epoch_*.pt              # ELNチェックポイント
├── dino_checkpoint.pt          # DINO最終モデル
└── dino_epoch_*.pt             # DINOチェックポイント

outputs/
├── training_curves.png         # ELN学習曲線
└── dino_training_curves.png    # DINO学習曲線
```

### **推論結果（ELN）**
```
outputs/
├── method1/                              # Method 1: 直接推論
│   └── stl10_00000_landmarks.png         # 特徴点マーク画像
│
└── method2/                              # Method 2: スライディング
    ├── heatmaps/                         # 個別ヒートマップ
    │   ├── stl10_00000_heatmap_k0.png    # K=0のヒートマップ
    │   └── ...                           # K=1~7
    ├── aggregated/                       # 集約結果
    │   ├── stl10_00000_agg_overlay.png   # 元画像に重ね合わせ
    │   └── stl10_00000_agg_heatmap.png   # ヒートマップのみ
    └── landmarks/                        # 特徴点マーク
        └── stl10_00000_landmarks.png
```

### **推論結果（DINO）**
```
outputs/
├── dino_method1/                         # ELNと同じ構造
│   └── stl10_00000_landmarks.png
│
└── dino_method2/
    ├── heatmaps/
    ├── aggregated/
    └── landmarks/
```

### **比較結果**
```
outputs/comparisons/
├── method1_stl10_00000_landmarks.png         # Method 1比較（横並び）
├── method2_overlay_*.png                     # Method 2オーバーレイ比較
├── method2_heatmap_*.png                     # Method 2ヒートマップ比較
├── method2_landmarks_*.png                   # Method 2特徴点比較
└── individual_k*_*.png                       # 個別K番目のヒートマップ比較
```

---

## 💡 コマンドリファレンス

### **データ準備**
```bash
# データダウンロード
podman run --rm -v $(pwd):/app eln-verify python src/download_data.py

# データセット確認
ls -lh data/images/
```

### **学習**
```bash
# ELN学習（CPU）
podman run --rm -v $(pwd):/app eln-verify python src/train.py

# ELN学習（GPU + AMP）
# .envでUSE_AMP=true に設定してから
podman run --rm -v $(pwd):/app --gpus all eln-verify python src/train.py

# DINO学習（GPU）
podman run --rm -v $(pwd):/app --gpus all eln-verify python src/train_dino.py

# 学習状況確認
ls -lh models/
```

### **推論**
```bash
# Method 1のみ
podman run --rm -v $(pwd):/app --gpus all \
  eln-verify python src/main.py --method 1 --model both

# Method 2のみ
podman run --rm -v $(pwd):/app --gpus all \
  eln-verify python src/main.py --method 2 --model both

# 全実行（推奨）
podman run --rm -v $(pwd):/app --gpus all \
  eln-verify python src/main.py --all --model both

# ELNのみ
podman run --rm -v $(pwd):/app --gpus all \
  eln-verify python src/main.py --all --model eln

# DINOのみ
podman run --rm -v $(pwd):/app --gpus all \
  eln-verify python src/main.py --all --model dino
```

### **比較**
```bash
# 比較画像生成
podman run --rm -v $(pwd):/app eln-verify python src/compare_heatmaps.py

# 結果確認
ls -lh outputs/comparisons/
```

---

## 🔧 損失関数モード

### **eq_only**（ベースライン）
```
L = L_eq + L_sparse + L_div
```

- 各ヒートマップの等変性のみ
- 最もシンプル
- 重心の安定性は保証されない

### **eq_center**（推奨）
```
L = L_eq + L_center + L_sparse + L_div
```

- **L_center追加**：重心そのものが等変的
- 重心推定タスクに最適
- 回転・平行移動に完全対応

### **full**（最強・デフォルト）
```
L = L_eq + L_center + L_agg + L_sparse + L_div
```

- **L_agg追加**：スライディング集約の一貫性
- ノイズ耐性最大
- Method 2で特に効果的

---

## 🎯 DINOモデルの選択

| モデル | パラメータ | 速度 | 精度 | 推奨用途 |
|--------|----------|------|------|---------|
| `dinov2_vits14` | 22M | ⚡⚡⚡ | ⭐⭐ | 高速実験 |
| `dinov2_vitb14` | 86M | ⚡⚡ | ⭐⭐⭐ | バランス型（推奨） |
| `dinov2_vitl14` | 304M | ⚡ | ⭐⭐⭐⭐ | 最高精度 |

`.env`で変更：
```bash
DINO_MODEL=dinov2_vitb14  # より高精度
```

---

## 🐛 トラブルシューティング

### **画像サイズエラー（DINO）**
```
AssertionError: Input image height 500 is not a multiple of patch height 14
```

**解決策**: `.env`で画像サイズを14の倍数に変更
```bash
RESIZE_TO=518  # 推奨（37×14）
# または
RESIZE_TO=504  # 代替（36×14）
```

### **GPU out of memory**

**解決策1**: バッチサイズを減らす
```bash
BATCH_SIZE=4  # デフォルト8から減らす
```

**解決策2**: 画像サイズを小さくする
```bash
RESIZE_TO=384  # 512から減らす
```

**解決策3**: 小さいDINOモデルを使う
```bash
DINO_MODEL=dinov2_vits14  # vitb14から変更
```

### **学習が遅い**

**解決策**: GPU + AMP有効化
```bash
USE_AMP=true
DEVICE=cuda
```

### **DataLoader警告**
```
UserWarning: 'pin_memory' argument is set as true but no accelerator is found
```

**解決策**: CPUの場合は自動調整されるので無視してOK

---

## 📊 実験例

### **実験1: ベースライン比較**
```bash
# 1. ELN（eq_center）学習
# .env: LOSS_MODE=eq_center
podman run --rm -v $(pwd):/app --gpus all eln-verify python src/train.py

# 2. 推論
podman run --rm -v $(pwd):/app --gpus all eln-verify python src/main.py --all --model eln

# 3. 結果確認
ls outputs/method1/
ls outputs/method2/aggregated/
```

### **実験2: ELN vs DINO比較**
```bash
# 1. 両方学習
podman run --rm -v $(pwd):/app --gpus all eln-verify python src/train.py
podman run --rm -v $(pwd):/app --gpus all eln-verify python src/train_dino.py

# 2. 両方推論
podman run --rm -v $(pwd):/app --gpus all eln-verify python src/main.py --all --model both

# 3. 比較画像生成
podman run --rm -v $(pwd):/app eln-verify python src/compare_heatmaps.py

# 4. 結果確認
ls outputs/comparisons/
```

### **実験3: 損失関数アブレーション**
```bash
# 実験3-1: eq_only
# .env: LOSS_MODE=eq_only
podman run --rm -v $(pwd):/app --gpus all eln-verify python src/train.py
mv models/eln_checkpoint.pt models/eln_eq_only.pt

# 実験3-2: eq_center
# .env: LOSS_MODE=eq_center
podman run --rm -v $(pwd):/app --gpus all eln-verify python src/train.py
mv models/eln_checkpoint.pt models/eln_eq_center.pt

# 実験3-3: full
# .env: LOSS_MODE=full
podman run --rm -v $(pwd):/app --gpus all eln-verify python src/train.py
mv models/eln_checkpoint.pt models/eln_full.pt

# 各モデルで推論して比較
```

---

## 📚 技術詳細

### **ELN（Efficient Localization Network）**

- **アーキテクチャ**: U-Net風の軽量CNN
- **出力**: K個のヒートマップ（128×128）
- **学習**: 自己教師あり（GT重心不要）
- **損失**: 等変性 + 中心等変性 + 正則化

### **DINO（DINOv2）**

- **バックボーン**: Vision Transformer（ViT）
- **事前学習**: Meta AIの大規模自己教師学習
- **デコーダ**: 軽量CNN（バックボーンは凍結）
- **特徴**: 意味的特徴抽出が強力

### **スライディングウィンドウ集約**
```python
# 疑似コード
for top in range(0, H, stride):
    for left in range(0, W, stride):
        patch = crop(image, top, left, crop_size)
        heatmap = model(patch)
        aggregate(heatmap, top, left)

final_heatmap = normalize(aggregated_heatmap)
```

---

## 📄 ライセンス

MIT License

---

## 🔗 参考文献

- **ELN**: Thewlis et al. "Unsupervised Learning of Landmarks by Descriptor Vector Exchange", ICCV 2019
- **DINOv2**: [https://github.com/facebookresearch/dinov2](https://github.com/facebookresearch/dinov2)
- **STL-10 Dataset**: [https://cs.stanford.edu/~acoates/stl10/](https://cs.stanford.edu/~acoates/stl10/)