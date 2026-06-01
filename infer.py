"""Run a trained YOLO checkpoint on a single image and save the annotated output.

Example:
    python infer.py --weights runs/detect/lung-tumor/weights/best.pt \\
                    --image samples/scan_001.png \\
                    --out predictions/scan_001.png
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=str, default="models/best.pt")
    p.add_argument("--image", type=str, required=True)
    p.add_argument("--out", type=str, default="predictions/out.png")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--device", type=str, default="0")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    results = model.predict(
        source=args.image,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        save=False,
        verbose=False,
    )

    result = results[0]
    annotated = result.plot()

    import cv2
    cv2.imwrite(str(out_path), annotated)

    n = len(result.boxes) if result.boxes is not None else 0
    print(f"Detected {n} tumor(s). Annotated image -> {out_path}")
    for i, box in enumerate(result.boxes or []):
        xyxy = box.xyxy[0].tolist()
        conf = float(box.conf[0])
        print(f"  [{i}] bbox={[round(v, 1) for v in xyxy]} conf={conf:.3f}")


if __name__ == "__main__":
    main()
