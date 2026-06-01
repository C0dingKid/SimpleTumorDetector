"""Train a YOLO model on the lung tumor dataset.

Examples:
    python train.py --data data/Lung-Cancer-1/data.yaml --epochs 100
    python train.py --model yolo11s.pt --epochs 200 --batch 32 --imgsz 640
    python train.py --resume runs/detect/train/weights/last.pt
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=str, default="data/Lung-Cancer-1/data.yaml",
                   help="Path to Ultralytics data.yaml")
    p.add_argument("--model", type=str, default="yolo11n.pt",
                   help="Pretrained checkpoint or model yaml (e.g. yolo11n.pt, yolov8s.pt)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", type=str, default="0",
                   help="CUDA device id, comma list, or 'cpu'")
    p.add_argument("--project", type=str, default="runs/detect")
    p.add_argument("--name", type=str, default="lung-tumor")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--resume", type=str, default=None,
                   help="Path to a last.pt to resume from (overrides --model)")
    p.add_argument("--patience", type=int, default=30,
                   help="Early-stop patience in epochs")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.resume:
        model = YOLO(args.resume)
        model.train(resume=True)
        return

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(
            f"{data_path} not found. Run scripts/download_dataset.py first."
        )

    model = YOLO(args.model)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        project=args.project,
        name=args.name,
        workers=args.workers,
        patience=args.patience,
        save=True,
        save_period=10,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
