"""Download the Roboflow lung-cancer-qmdnh-kps7i dataset in YOLOv8 format.

Requires ROBOFLOW_API_KEY in the environment. Get one at
https://app.roboflow.com/settings/api (free account is fine).

Run from the project root:
    ROBOFLOW_API_KEY=xxx python scripts/download_dataset.py
"""

import os
import sys
from pathlib import Path

from roboflow import Roboflow

WORKSPACE = "yolo-usyrb"
PROJECT = "lung-cancer-qmdnh-kps7i"
VERSION = 1
FORMAT = "yolov8"


def main() -> int:
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        print("ERROR: ROBOFLOW_API_KEY env var is not set.", file=sys.stderr)
        return 1

    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(exist_ok=True)
    os.chdir(out_dir)

    rf = Roboflow(api_key=api_key)
    project = rf.workspace(WORKSPACE).project(PROJECT)
    dataset = project.version(VERSION).download(FORMAT)

    print(f"\nDataset downloaded to: {dataset.location}")
    print(f"data.yaml: {Path(dataset.location) / 'data.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
