import argparse
from pathlib import Path

from ultralytics import RTDETR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate Haze-RT-DETR.")
    parser.add_argument("--weights", required=True, help="Checkpoint path.")
    parser.add_argument("--data", default="configs/datasets/visdrone.yaml", help="Dataset YAML path.")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", default="runs/val")
    parser.add_argument("--name", default="haze-rt-detr")
    parser.add_argument("--save-json", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = RTDETR(args.weights)
    results = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        save_json=args.save_json,
        project=args.project,
        name=args.name,
    )

    print("\nValidation summary")
    for key, value in results.results_dict.items():
        print(f"{key}: {value}")

    save_dir = Path(results.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    summary_file = save_dir / "metrics_summary.txt"
    with summary_file.open("w", encoding="utf-8") as f:
        for key, value in results.results_dict.items():
            f.write(f"{key}: {value}\n")
    print(f"\nSaved summary to {summary_file}")


if __name__ == "__main__":
    main()

