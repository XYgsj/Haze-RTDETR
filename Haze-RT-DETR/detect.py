import argparse

from ultralytics import RTDETR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Haze-RT-DETR inference.")
    parser.add_argument("--weights", required=True, help="Checkpoint path.")
    parser.add_argument("--source", required=True, help="Image, video, directory, or stream source.")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--name", default="exp")
    parser.add_argument("--show-conf", action="store_true")
    parser.add_argument("--show-labels", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = RTDETR(args.weights)
    model.predict(
        source=args.source,
        conf=args.conf,
        device=args.device,
        project=args.project,
        name=args.name,
        save=True,
        show_conf=args.show_conf,
        show_labels=args.show_labels,
    )


if __name__ == "__main__":
    main()

