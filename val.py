"""Validate an AWI-YOLO checkpoint on the validation split."""

import argparse
from pathlib import Path

from ultralytics import YOLO
from ultralytics.models.yolo.awi_obb import RGBIRYOLO

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("detect", "obb"), default="detect")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default=None)
    parser.add_argument("--project", type=Path, default=ROOT / "runs/val")
    args = parser.parse_args()
    paired = args.task == "obb"
    name = "AWI-YOLO-OBB" if paired else "AWI-YOLO"
    weights = args.weights or ROOT / "runs" / name / "weights/best.pt"
    data = args.data or ROOT / ("dronevehicle.yaml" if paired else "visdrone.yaml")
    if not weights.is_file():
        raise FileNotFoundError(weights)
    model = (RGBIRYOLO if paired else YOLO)(str(weights.resolve()))
    model.val(
        data=str(data.resolve()), split="val", batch=args.batch, device=args.device, workers=args.workers,
        imgsz=640, half=False, conf=0.001, iou=0.7, max_det=300, plots=False,
        project=str(args.project.resolve()), name=name,
    )


if __name__ == "__main__":
    main()
