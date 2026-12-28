"""Train the complete AWI-YOLO model on VisDrone or paired DroneVehicle."""

import argparse
from pathlib import Path

from ultralytics import YOLO
from ultralytics.models.yolo.awi_obb import RGBIRYOLO

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("detect", "obb"), default="detect")
    parser.add_argument("--data", type=Path, help="Dataset YAML")
    parser.add_argument("--project", type=Path, default=ROOT / "runs")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--plots", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    paired = args.task == "obb"
    name = "AWI-YOLO-OBB" if paired else "AWI-YOLO"
    data = args.data or ROOT / ("dronevehicle.yaml" if paired else "visdrone.yaml")
    model = (RGBIRYOLO if paired else YOLO)(str(ROOT / "ultralytics/cfg/models/11" / f"{name}.yaml"))
    model.train(
        data=str(data.resolve()), project=str(args.project.resolve()), name=name,
        epochs=args.epochs, patience=args.patience if args.patience is not None else (100 if paired else 50),
        batch=args.batch, imgsz=640, seed=args.seed, workers=args.workers, device=args.device,
        pretrained=False, optimizer="SGD" if paired else "auto", lr0=0.01, momentum=0.937,
        amp=not paired if args.amp is None else args.amp, plots=args.plots,
    )


if __name__ == "__main__":
    main()
