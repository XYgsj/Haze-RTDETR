import argparse
import random

import numpy as np
import torch
from ultralytics import RTDETR


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Haze-RT-DETR.")
    parser.add_argument("--model", default="models/Haze-RT-DETR.yaml", help="Model YAML path.")
    parser.add_argument("--data", default="configs/datasets/visdrone.yaml", help="Dataset YAML path.")
    parser.add_argument("--weights", default=None, help="Optional checkpoint to load before training.")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", default="runs/train")
    parser.add_argument("--name", default="haze-rt-detr")
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    model = RTDETR(args.model)
    if args.weights:
        model.load(args.weights)

    model.train(
        data=args.data,
        cache=args.cache,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=args.project,
        name=args.name,
        patience=args.patience,
        seed=args.seed,
        warmup_epochs=3.0,
        label_smoothing=0.1,
        dropout=0.1,
        weight_decay=0.0001,
        cls=0.65,
        cos_lr=True,
    )


if __name__ == "__main__":
    main()

