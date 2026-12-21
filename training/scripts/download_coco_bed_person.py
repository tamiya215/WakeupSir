"""Download only COCO 2017 images containing `bed` (plus optional extra `person` images)
and convert annotations to 2-class YOLO format:
    0: person
    1: bed
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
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
        if not resp.content.startswith(b"\xff\xd8"):
            return False
        temp = dest.with_suffix(".jpg.part")
        temp.write_bytes(resp.content)
        temp.replace(dest)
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
    cache_dir: Path | None = None,
    keep_cached_person: bool = False,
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
        retained = set()
        if keep_cached_person and cache_dir is not None:
            cached_names = {image.name for image in (cache_dir / "images" / split).glob("*.jpg")}
            retained = {img_id for img_id in person_only_img_ids if images[img_id]["file_name"] in cached_names}
            if len(retained) > extra_person:
                raise ValueError("The cache has more person-only images than requested.")
        sampled = rng.sample(
            sorted(person_only_img_ids - retained),
            min(extra_person, len(person_only_img_ids)) - len(retained),
        )
        selected_ids.extend(sorted(retained))
        selected_ids.extend(sampled)

    img_dir = out_dir / "images" / split
    lbl_dir = out_dir / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    selected_files = {images[img_id]["file_name"] for img_id in selected_ids}
    if any(path.name not in selected_files for path in img_dir.glob("*.jpg")):
        raise ValueError(f"{img_dir} contains images outside this selection. Use a new --out directory.")

    print(
        f"[COCO:{split}] Selected {len(selected_ids)} images "
        f"(bed-containing={len(bed_img_ids)}, extra-person={len(selected_ids) - len(bed_img_ids)})"
    )

    retry = requests.adapters.Retry(
        total=3, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504)
    )
    adapter = requests.adapters.HTTPAdapter(pool_maxsize=workers, max_retries=retry)

    ok_count = 0
    fail_count = 0
    person_boxes = 0
    bed_boxes = 0

    def task(img_id: int) -> tuple[int, bool]:
        info = images[img_id]
        dest = img_dir / info["file_name"]
        if cache_dir is not None and not dest.exists():
            cached = cache_dir / "images" / split / dest.name
            if cached.is_file() and cached.stat().st_size:
                temp = dest.with_suffix(".jpg.part")
                shutil.copyfile(cached, temp)
                temp.replace(dest)
        ok = download_image(session, split, info["file_name"], dest)
        return img_id, ok

    with requests.Session() as session, ThreadPoolExecutor(max_workers=workers) as pool:
        session.mount("http://", adapter)
        session.mount("https://", adapter)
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
        default=Path(__file__).resolve().parent.parent / "datasets" / "coco_bed_person_v1_1",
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
        default=3600,
        help="Extra person-only images to sample from train2017 (for standing/out-of-bed person variety)",
    )
    parser.add_argument(
        "--extra-person-val",
        type=int,
        default=300,
        help="Extra person-only images to sample from val2017",
    )
    parser.add_argument("--workers", type=int, default=16, help="Parallel download threads")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--cache", type=Path, default=Path(__file__).resolve().parents[1] / "datasets" / "coco_bed_person")
    parser.add_argument("--keep-cached-person", action="store_true", help="Keep cached train person-only images when expanding")
    parser.add_argument("--split", choices=("train", "val", "both"), default="both")
    args = parser.parse_args()

    train_json, val_json = ensure_annotations(args.raw)
    stats = {}
    for split, annotations, count in (
        ("train", train_json, args.extra_person_train),
        ("val", val_json, args.extra_person_val),
    ):
        if args.split in (split, "both"):
            stats[split] = process_split(
                split, annotations, args.out, count, args.workers, args.seed, args.cache,
                keep_cached_person=args.keep_cached_person and split == "train",
            )
    print(stats)
    if any(split["failed"] for split in stats.values()):
        raise SystemExit("Some COCO downloads failed; rerun to fill the cache before training.")
    if args.split != "both":
        return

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
    print("yaml: ", args.out / "data.yaml")


if __name__ == "__main__":
    main()
