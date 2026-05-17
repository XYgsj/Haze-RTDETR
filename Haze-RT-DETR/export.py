import argparse

from ultralytics import RTDETR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Haze-RT-DETR checkpoints.")
    parser.add_argument("--weights", required=True, help="Checkpoint path.")
    parser.add_argument("--format", default="onnx", help="Export format, e.g. onnx or engine.")
    parser.add_argument("--simplify", action="store_true", help="Enable export simplification when supported.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = RTDETR(args.weights)
    model.export(format=args.format, simplify=args.simplify)


if __name__ == "__main__":
    main()

