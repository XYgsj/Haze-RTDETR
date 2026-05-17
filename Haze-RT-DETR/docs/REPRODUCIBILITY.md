# Reproducibility guide

This note records the minimum information needed to reproduce the public results.

## 1. Environment

Recommended baseline:

- Python 3.10
- PyTorch 2.2.x
- CUDA 12.1

Install:

```bash
pip install -r requirements.txt
```

## 2. Dataset

Place raw data under `datasets/` and use the matching YAML template from `configs/datasets/`.

Before release, record:

- official dataset source
- exact train/val/test split
- any filtering rules
- label conversion scripts, if used
- whether the reported test split is public or private

## 3. Main training command

```bash
python train.py \
  --model models/Haze-RT-DETR.yaml \
  --data configs/datasets/visdrone.yaml \
  --epochs 500 \
  --imgsz 640 \
  --batch 6 \
  --device 0 \
  --seed 42
```

## 4. Evaluation command

```bash
python val.py \
  --weights weights/haze-rt-detr.pt \
  --data configs/datasets/visdrone.yaml \
  --split test \
  --imgsz 640 \
  --batch 4 \
  --device 0
```

## 5. What still needs to be filled before publication

- paper title and author list
- final benchmark table
- public checkpoint URLs
- exact dataset citation / download URLs
- any non-default hyperparameters used in the final manuscript

