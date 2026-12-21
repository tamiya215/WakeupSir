"""Merge COCO bed+person subset with a Roboflow lying-in-bed YOLO dataset into
a unified 2-class dataset (`0: person`, `1: bed`), auto-labeling missing `bed`
boxes in the Roboflow images using a pretrained YOLO11 model.
"""

from __future__ import annotations

import argparse
import random
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

import yaml
from tqdm import tqdm

COCO_BED_CLASS_ID = 59  # COCO 80-class index for 'bed'
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_split_dirs(root: Path) -> list[tuple[str, Path, Path]]:
    """Find (target_split, images_dir, labels_dir) in a Roboflow or standard YOLO export."""
    splits: list[tuple[str, Path, Path]] = []
    mapping = {
        "train": "train",
        "valid": "val",
        "val": "val",
        "test": "val",  # fold small test split into val if present
    }
    for src_name, dst_split in mapping.items():
        # Roboflow layout: <root>/<split>/images and <root>/<split>/labels
        img_dir = root / src_name / "images"
        lbl_dir = root / src_name / "labels"
        if img_dir.is_dir() and lbl_dir.is_dir():
            splits.append((dst_split, img_dir, lbl_dir))
            continue
        # Standard YOLO layout: <root>/images/<split> and <root>/labels/<split>
        img_dir2 = root / "images" / src_name
        lbl_dir2 = root / "labels" / src_name
        if img_dir2.is_dir() and lbl_dir2.is_dir():
            splits.append((dst_split, img_dir2, lbl_dir2))
    return splits


def copy_coco_subset(coco_dir: Path, out_dir: Path, holdout: bool) -> dict[str, int]:
    counts = {"train": 0, "val": 0, "test": 0}
    for split in counts:
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        src_imgs = coco_dir / "images" / split
        src_lbls = coco_dir / "labels" / split
        if not src_imgs.is_dir():
            continue
        images = sorted(p for p in src_imgs.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        reserved = set()
        if split == "val" and holdout:
            groups = {"bed": [], "person": []}
            for image in images:
                labels = (src_lbls / f"{image.stem}.txt").read_text(encoding="utf-8").splitlines()
                groups["bed" if any(label.startswith("1 ") for label in labels) else "person"].append(image)
            rng = random.Random(42)
            for group in groups.values():
                reserved.update(rng.sample(group, len(group) // 2))
        for img_path in tqdm(images, desc=f"Copy COCO {split}"):
            lbl_path = src_lbls / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue
            target = "test" if img_path in reserved else split
            dst_imgs = out_dir / "images" / target
            dst_lbls = out_dir / "labels" / target
            dst_name = f"coco_{img_path.name}"
            dst_img = dst_imgs / dst_name
            dst_lbl = dst_lbls / f"coco_{img_path.stem}.txt"
            if not dst_img.exists():
                shutil.copyfile(img_path, dst_img)
            if not dst_lbl.exists():
                shutil.copyfile(lbl_path, dst_lbl)
            counts[target] += 1
    return counts


def parse_yolo_lines_as_person(lbl_path: Path) -> list[str]:
    """Remap all existing Roboflow lying-person labels to class 0 (`person`)."""
    lines: list[str] = []
    if not lbl_path.exists():
        return lines
    for raw in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        # Support bbox (5 values) or polygon (convert polygon to enclosing bbox)
        coords = [float(x) for x in parts[1:]]
        if len(coords) == 4:
            cx, cy, w, h = coords
        elif len(coords) >= 6 and len(coords) % 2 == 0:
            xs = coords[0::2]
            ys = coords[1::2]
            x1, x2 = max(0.0, min(xs)), min(1.0, max(xs))
            y1, y2 = max(0.0, min(ys)), min(1.0, max(ys))
            w, h = x2 - x1, y2 - y1
            cx, cy = x1 + w / 2.0, y1 + h / 2.0
        else:
            continue
        if w <= 0.0 or h <= 0.0:
            continue
        lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def roboflow_holdout(splits: list[tuple[str, Path, Path]]) -> dict[str, str]:
    """Keep all Roboflow exports derived from the same source photo together."""
    groups = defaultdict(list)
    for _, images, _ in splits:
        for image in images.iterdir():
            if image.suffix.lower() in IMAGE_EXTS:
                source = image.name.split(".rf.", 1)[0].split("-fotor-", 1)[0]
                groups[source].append(image.name)
    sources = sorted(groups)
    random.Random(42).shuffle(sources)
    targets = {}
    target_size = sum(map(len, groups.values())) // 10
    for split in ("test", "val"):
        size = 0
        while size < target_size and sources:
            names = groups[sources.pop()]
            targets.update(dict.fromkeys(names, split))
            size += len(names)
    for source in sources:
        targets.update(dict.fromkeys(groups[source], "train"))
    return targets


def import_roboflow(
    rf_source: Path,
    out_dir: Path,
    autolabel_model: str,
    bed_conf: float,
    device: str,
    holdout: bool,
    label_cache: Path | None,
) -> dict[str, int]:
    extract_dir = rf_source
    if rf_source.is_file() and rf_source.suffix.lower() == ".zip":
        extract_dir = rf_source.parent / f"{rf_source.stem}_extracted"
        if not extract_dir.exists():
            print(f"[Roboflow] Extracting {rf_source.name} -> {extract_dir}")
            extract_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(rf_source, "r") as zf:
                zf.extractall(extract_dir)

    splits = find_split_dirs(extract_dir)
    if not splits:
        raise FileNotFoundError(
            f"Could not find YOLO train/valid image & label folders inside {extract_dir}"
        )

    teacher = None
    if autolabel_model.lower() != "none" and label_cache is None:
        from ultralytics import YOLO

        print(f"[Roboflow] Loading teacher model '{autolabel_model}' for bed auto-labeling...")
        teacher = YOLO(autolabel_model)

    holdout_targets = roboflow_holdout(splits) if holdout else {}
    counts = {"train": 0, "val": 0, "test": 0, "bed_boxes_added": 0}
    for split in counts.keys() - {"bed_boxes_added"}:
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    for original_split, img_dir, lbl_dir in splits:
        img_paths = [p for p in sorted(img_dir.iterdir()) if p.suffix.lower() in IMAGE_EXTS]
        for img_path in tqdm(img_paths, desc=f"Import Roboflow {img_dir.parent.name}"):
            dst_split = holdout_targets.get(img_path.name, original_split)
            dst_imgs = out_dir / "images" / dst_split
            dst_lbls = out_dir / "labels" / dst_split
            prefix = f"rf_{img_dir.parent.name}_"
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            lines = parse_yolo_lines_as_person(lbl_path)

            if label_cache is not None and dst_split != "test":
                cached = label_cache / "labels" / original_split / f"{prefix}{img_path.stem}.txt"
                bed_lines = [line for line in cached.read_text(encoding="utf-8").splitlines() if line.startswith("1 ")]
                lines.extend(bed_lines)
                counts["bed_boxes_added"] += len(bed_lines)
            elif teacher is not None and dst_split != "test":
                results = teacher.predict(
                    source=str(img_path),
                    classes=[COCO_BED_CLASS_ID],
                    conf=bed_conf,
                    device=device,
                    verbose=False,
                )
                for res in results:
                    if res.boxes is None or len(res.boxes) == 0:
                        continue
                    for xywhn in res.boxes.xywhn.cpu().tolist():
                        cx, cy, w, h = xywhn
                        lines.append(f"1 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                        counts["bed_boxes_added"] += 1

            shutil.copyfile(img_path, dst_imgs / f"{prefix}{img_path.name}")
            (dst_lbls / f"{prefix}{img_path.stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""),
                encoding="utf-8",
            )
            counts[dst_split] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge COCO bed+person and Roboflow datasets")
    parser.add_argument(
        "--coco",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "datasets" / "coco_bed_person_v1_1",
        help="Path to COCO bed+person YOLO dataset",
    )
    parser.add_argument(
        "--roboflow",
        type=Path,
        required=True,
        help="Path to Roboflow YOLO zip file or extracted folder",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "datasets" / "wakeupsir_v1_1_grouped",
        help="Merged output dataset directory",
    )
    parser.add_argument(
        "--autolabel-model",
        type=str,
        default="yolo11l.pt",
        help="Pretrained COCO YOLO model for auto-labeling bed boxes in Roboflow images (or 'none')",
    )
    parser.add_argument("--bed-conf", type=float, default=0.30, help="Confidence threshold for bed auto-labeling")
    parser.add_argument("--device", type=str, default="0", help="CUDA device for auto-labeling ('0' or 'cpu')")
    parser.add_argument("--label-cache", type=Path, help="Reuse Roboflow bed labels from an existing merged dataset")
    parser.add_argument("--holdout", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    coco_counts = copy_coco_subset(args.coco, args.out, args.holdout)
    rf_counts = import_roboflow(
        args.roboflow, args.out, args.autolabel_model, args.bed_conf, args.device, args.holdout, args.label_cache
    )
    for split, coco_count in coco_counts.items():
        images = args.out / "images" / split
        if sum(path.suffix.lower() in IMAGE_EXTS for path in images.iterdir()) != coco_count + rf_counts[split]:
            raise ValueError(f"{images} contains stale files. Use a new --out directory.")

    data_yaml = {
        "path": args.out.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "person", 1: "bed"},
    }
    if args.holdout:
        data_yaml["test"] = "images/test"
    yaml_path = args.out / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    print("\n=== Merged WakeupSir Dataset Summary ===")
    print("COCO:    ", coco_counts)
    print("Roboflow:", rf_counts)
    print("Total train:", coco_counts["train"] + rf_counts["train"])
    print("Total val:  ", coco_counts["val"] + rf_counts["val"])
    print("Total test: ", coco_counts["test"] + rf_counts["test"])
    print("data.yaml:  ", yaml_path)


if __name__ == "__main__":
    main()
