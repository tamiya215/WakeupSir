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
        default=Path(__file__).resolve().parents[1] / "datasets" / "wakeupsir_v1_1_grouped" / "data.yaml",
        help="Path to dataset data.yaml",
    )
    parser.add_argument("--model", default=str(Path(__file__).resolve().parents[1] / "datasets" / "yolo11n.pt"))
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (16 fits comfortably on 8 GB RTX 3070)")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--device", type=str, default="0", help="CUDA device")
    parser.add_argument("--name", default="yolo11n_person_bed_640_v1_1_grouped")
    parser.add_argument("--freeze", type=int, default=10)
    parser.add_argument("--lr0", type=float, default=0.0015)
    parser.add_argument("--optimizer", default="AdamW")
    parser.add_argument("--cache", choices=("ram", "disk"), default=None)
    parser.add_argument("--teacher", type=Path, help="Optional frozen checkpoint for feature distillation")
    parser.add_argument("--distillation-weight", type=float, default=1.0)
    parser.add_argument("--resume", type=Path, help="Resume an interrupted run from last.pt")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent.parent / "runs" / "detect"
    if args.resume:
        YOLO(str(args.resume)).train(resume=True)
        return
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
        exist_ok=False,
        patience=15,
        pretrained=True,
        cls_remap=True,
        freeze=args.freeze,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=0.1,
        warmup_epochs=1.0,
        warmup_bias_lr=0.0,
        cos_lr=True,
        cache=args.cache or False,
        distill_model=str(args.teacher.resolve()) if args.teacher else None,
        dis=args.distillation_weight,
        amp=True,
        # Bedroom / wide-angle camera friendly augmentations
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,  # vary brightness for dark/morning rooms
        degrees=10.0,
        fliplr=0.5,
        mosaic=0.5,
        close_mosaic=6,
    )
    print("\n=== Training Complete ===")
    print("Save dir:", results.save_dir)
    print("Best weights:", Path(results.save_dir) / "weights" / "best.pt")


if __name__ == "__main__":
    main()
