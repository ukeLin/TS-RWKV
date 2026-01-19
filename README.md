# TS-RWKV

## Quick Start

### 1. Installation

```bash
pip install torch torchvision timm einops loguru ruamel.yaml bunch
```

### 2. Training

```bash
# Basic training
python train.py -dp ../dataset/CHUAC -bs 48

# Training with validation split
python train.py -dp ../dataset/CHUAC -bs 48 --val
```

### 3. Testing

```bash
python test_chuac.py -dp ../dataset/CHUAC -mp ./saved_chuac/best_model.pth
```

