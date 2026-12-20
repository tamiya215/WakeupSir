"""Download only COCO 2017 images containing `bed` (plus optional extra `person` images)
and convert annotations to 2-class YOLO format:
    0: person
    1: bed
"""

from __future__ import annotations

import argparse
import json
import random
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from tqdm import tqdm

ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_IMAGE_BASE = "http://images.cocodataset.org"

# Official COCO 2017 category IDs -> WakeupSir 2-class IDs
COCO_TO_WAKEUPSIR = {
    1: 0,   # person -> 0
    65: 1,  # bed    -> 1
}


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with open(tmp, "wb") as f, tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            desc=dest.name,
        ) as bar:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
    tmp.replace(dest)


def ensure_annotations(raw_dir: Path) -> tuple[Path, Path]:
    train_json = raw_dir / "annotations" / "instances_train2017.json"
    val_json = raw_dir / "annotations" / "instances_val2017.json"
    if train_json.exists() and val_json.exists():
        return train_json, val_json

    zip_path = raw_dir / "annotations_trainval2017.zip"
    print(f"[COCO] Downloading annotations zip -> {zip_path}")
    download_file(ANNOTATIONS_URL, zip_path)

    print("[COCO] Extracting instances_train2017.json and instances_val2017.json...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in ("annotations/instances_train2017.json", "annotations/instances_val2017.json"):
            zf.extract(member, raw_dir)
    return train_json, val_json


def convert_bbox_to_yolo(
    bbox: list[float], img_w: int, img_h: int
) -> tuple[float, float, float, float] | None:
    x, y, w, h = bbox
    if w <= 1.0 or h <= 1.0 or img_w <= 0 or img_h <= 0:
        return None
    cx = max(0.0, min(1.0, (x + w / 2.0) / img_w))
    cy = max(0.0, min(1.0, (y + h / 2.0) / img_h))
    nw = max(0.0, min(1.0, w / img_w))
    nh = max(0.0, min(1.0, h / img_h))
    if nw <= 0.0 or nh <= 0.0:
        return None
    return cx, cy, nw, nh


def download_image(session: requests.Session, split: str, file_name: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    url = f"{COCO_IMAGE_BASE}/{split}2017/{file_name}"
    try:
        resp = session.get(url, timeout=30)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
        return True
    except Exception:
        return False


def process_split(
    split: str,
    ann_path: Path,
    out_dir: Path,
    extra_person: int,
    workers: int,
    seed: int,
) -> dict[str, int]:
    print(f"[COCO] Parsing {ann_path.name}...")
    with open(ann_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    images = {img["id"]: img for img in data["images"]}
    anns_by_img: dict[int, list[dict]] = {}
    bed_img_ids: set[int] = set()
    person_only_img_ids: set[int] = set()

    for ann in data["annotations"]:
        cat_id = ann["category_id"]
        if cat_id not in COCO_TO_WAKEUPSIR:
            continue
        if ann.get("iscrowd", 0) == 1:
            continue
        img_id = ann["image_id"]
        anns_by_img.setdefault(img_id, []).append(ann)
        if cat_id == 65:
            bed_img_ids.add(img_id)
        elif cat_id == 1:
            person_only_img_ids.add(img_id)

    person_only_img_ids -= bed_img_ids
    selected_ids = sorted(bed_img_ids)

    if extra_person > 0 and person_only_img_ids:
        rng = random.Random(seed)
        sampled = rng.sample(
            sorted(person_only_img_ids),
            min(extra_person, len(person_only_img_ids)),
        )
        selected_ids.extend(sampled)

    img_dir = out_dir / "images" / split
    lbl_dir = out_dir / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[COCO:{split}] Selected {len(selected_ids)} images "
        f"(bed-containing={len(bed_img_ids)}, extra-person={len(selected_ids) - len(bed_img_ids)})"
    )

    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=workers, pool_maxsize=workers)
    session.mount("http://", adapter)
    session.mount("https://", adapter)

    ok_count = 0
    fail_count = 0
    person_boxes = 0
    bed_boxes = 0

    def task(img_id: int) -> tuple[int, bool]:
        info = images[img_id]
        dest = img_dir / info["file_name"]
        ok = download_image(session, split, info["file_name"], dest)
        return img_id, ok

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(task, img_id) for img_id in selected_ids]
        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"COCO {split}"):
            img_id, ok = fut.result()
            if not ok:
                fail_count += 1
                continue
            info = images[img_id]
            w, h = info["width"], info["height"]
            lines: list[str] = []
            for ann in anns_by_img.get(img_id, []):
                cls_id = COCO_TO_WAKEUPSIR[ann["category_id"]]
                yolo_box = convert_bbox_to_yolo(ann["bbox"], w, h)
                if yolo_box is None:
                    continue
                cx, cy, nw, nh = yolo_box
                lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                if cls_id == 0:
                    person_boxes += 1
                else:
                    bed_boxes += 1
            stem = Path(info["file_name"]).stem
            (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            ok_count += 1

    return {
        "images": ok_count,
        "failed": fail_count,
        "person_boxes": person_boxes,
        "bed_boxes": bed_boxes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download COCO 2017 bed+person subset in YOLO format")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "datasets" / "coco_bed_person",
        help="Output dataset directory",
    )
    parser.add_argument(
        "--raw",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "datasets" / "coco_raw",
        help="Directory to cache COCO annotations zip",
    )
    parser.add_argument(
        "--extra-person-train",
        type=int,
        default=400,
        help="Extra person-only images to sample from train2017 (for standing/out-of-bed person variety)",
    )
    parser.add_argument(
        "--extra-person-val",
        type=int,
        default=50,
        help="Extra person-only images to sample from val2017",
    )
    parser.add_argument("--workers", type=int, default=16, help="Parallel download threads")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    train_json, val_json = ensure_annotations(args.raw)
    train_stats = process_split("train", train_json, args.out, args.extra_person_train, args.workers, args.seed)
    val_stats = process_split("val", val_json, args.out, args.extra_person_val, args.workers, args.seed)

    yaml_text = (
        f"path: {args.out.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: person\n"
        "  1: bed\n"
    )
    (args.out / "data.yaml").write_text(yaml_text, encoding="utf-8")

    print("\n=== COCO bed+person summary ===")
    print("train:", train_stats)
    print("val:  ", val_stats)
    print("yaml: ", args.out / "data.yaml")


if __name__ == "__main__":
    main()
