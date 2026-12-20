"""Fine-tune YOLO11n on the merged 2-class (0: person, 1: bed) WakeupSir dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 2-class YOLO11n for WakeupSir")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "datasets" / "wakeupsir_v1" / "data.yaml",
        help="Path to dataset data.yaml",
    )
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="Base YOLO11 checkpoint")
    parser.add_argument("--epochs", type=int, default=60, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (16 fits comfortably on 8 GB RTX 3070)")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--device", type=str, default="0", help="CUDA device")
    parser.add_argument("--name", type=str, default="yolo11n_person_bed_640", help="Run name")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent.parent / "runs" / "detect"
    model = YOLO(args.model)
    results = model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(project_dir),
        name=args.name,
        exist_ok=True,
        patience=15,
        pretrained=True,
        amp=True,
        # Bedroom / wide-angle camera friendly augmentations
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,  # vary brightness for dark/morning rooms
        degrees=10.0,
        fliplr=0.5,
        mosaic=1.0,
        close_mosaic=10,
    )
    print("\n=== Training Complete ===")
    print("Save dir:", results.save_dir)
    print("Best weights:", Path(results.save_dir) / "weights" / "best.pt")


if __name__ == "__main__":
    main()
