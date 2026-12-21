"""Compare person and bed detectors on labeled WakeupSir holdout images."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import types
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import box_iou, nms
from ultralytics import YOLO
from ultralytics.utils.metrics import compute_ap

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
OUTPUT_NAMES = [f"{head}{stage}" for stage in range(3) for head in ("box", "score")]
SCORE_THRESHOLD = 0.25
NMS_IOU = 0.7
MAX_DETECTIONS = 12


def raw_detect_forward(self, features):
    return tuple(head[i](features[i]) for i in range(self.nl) for head in (self.cv2, self.cv3))


def raw_model(weights: Path, device: str):
    model = YOLO(str(weights)).model.float().eval().to(device)
    model.fuse()
    head = model.model[-1]
    head.forward = types.MethodType(raw_detect_forward, head)
    return model


def preprocess(path: Path, size: int):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode {path}")
    h, w = image.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = round(w * scale), round(h * scale)
    x, y = (size - nw) // 2, (size - nh) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[y : y + nh, x : x + nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    chw = torch.from_numpy(rgb.transpose(2, 0, 1).astype(np.float32) / 255)
    return chw, (w, h, nw, nh, x, y)


def decode(outputs, geometry, confidence, top_k, exponents=None):
    boxes, scores, classes = [], [], []
    width, height, nw, nh, pad_x, pad_y = geometry
    for stage, (box, logits) in enumerate(zip(outputs[::2], outputs[1::2])):
        threshold = math.log(confidence / (1 - confidence))
        if exponents is not None:
            step = 2.0 ** exponents[f"score{stage}"]
            threshold = round(threshold / step) * step
        row, col, cls = torch.where(logits.permute(1, 2, 0) > threshold)
        stride = 8 << stage
        center = (torch.stack((col, row), dim=1) + 0.5) * stride
        distributions = box[:, row, col].T.reshape(-1, 4, 16).softmax(dim=-1)
        distances = (distributions @ torch.arange(16, device=box.device, dtype=box.dtype)) * stride
        xyxy = torch.cat((center - distances[:, :2], center + distances[:, 2:]), dim=1)
        xyxy[:, 0::2] = ((xyxy[:, 0::2] - pad_x) * width / nw).trunc()
        xyxy[:, 1::2] = ((xyxy[:, 1::2] - pad_y) * height / nh).trunc()
        boxes.append(xyxy)
        scores.append(logits[cls, row, col].sigmoid())
        classes.append(cls)
    boxes, scores, classes = map(torch.cat, (boxes, scores, classes))
    # ESP-DL computes inclusive pixel area and uses class-agnostic NMS.
    inclusive = boxes.clone()
    inclusive[:, 2:] += 1
    order = scores.argsort(descending=True, stable=True)
    ranks = torch.arange(len(scores), 0, -1, device=scores.device, dtype=scores.dtype)
    keep = order[nms(inclusive[order], ranks, NMS_IOU)[:top_k]]
    boxes = boxes[keep]
    boxes[:, 0::2].clamp_(0, width - 1)
    boxes[:, 1::2].clamp_(0, height - 1)
    return boxes.cpu(), scores[keep].cpu(), classes[keep].cpu()


def match(prediction, targets, class_id):
    boxes, scores, classes = prediction
    selected = classes == class_id
    overlaps = box_iou(boxes[selected], targets)
    rows = []
    for score, ious in zip(scores[selected].tolist(), overlaps):
        hit = bool(len(ious) and ious.max() >= 0.5)
        if hit:
            overlaps[:, ious.argmax()] = -1
        rows.append((score, hit))
    return rows


def summarize(items):
    total = sum(targets for targets, _, _ in items)
    fixed = [row for _, matches, _ in items for row in matches]
    true_scores = [score for score, hit in fixed if hit]
    ranked = sorted((row for _, _, matches in items for row in matches), key=lambda row: -row[0])
    ap = 0.0
    if ranked:
        tp = np.cumsum([hit for _, hit in ranked])
        ap = float(compute_ap(tp / total, tp / np.arange(1, len(tp) + 1))[0])
    return {
        "images": len(items),
        "positive_images": sum(targets > 0 for targets, _, _ in items),
        "detected_images": sum(any(hit for _, hit in matches) for _, matches, _ in items),
        "ground_truth": total,
        "detections": len(fixed),
        "true_positives": len(true_scores),
        "precision": len(true_scores) / max(len(fixed), 1),
        "recall": len(true_scores) / total,
        "median_confidence": float(np.median([score for score, _ in fixed])) if fixed else None,
        "median_tp_confidence": float(np.median(true_scores)) if true_scores else None,
        "ap50": ap,
    }


def dataset_fingerprint(dataset: Path, split: str) -> str:
    digest = hashlib.sha256()
    for image in sorted((dataset / "images" / split).iterdir()):
        if image.suffix.lower() in IMAGE_EXTS:
            label = dataset / "labels" / split / f"{image.stem}.txt"
            digest.update(image.name.encode("utf-8"))
            for path in (image, label):
                digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


@torch.inference_mode()
def evaluate(forward, dataset: Path, size: int, device: str, class_ids=(0, 1),
             exponents=None, batch_size=1, split="test"):
    items = defaultdict(list)
    images = sorted(path for path in (dataset / "images" / split).iterdir()
                    if path.suffix.lower() in IMAGE_EXTS)
    for start in range(0, len(images), batch_size):
        paths = images[start : start + batch_size]
        samples = [preprocess(path, size) for path in paths]
        outputs = forward(torch.stack([image for image, _ in samples]).to(device))
        for index, (path, (_, geometry)) in enumerate(zip(paths, samples)):
            width, height = geometry[:2]
            groups = {}
            label = dataset / "labels" / split / f"{path.stem}.txt"
            targets = defaultdict(list)
            for row in label.read_text(encoding="utf-8").splitlines():
                cls, x, y, w, h = map(float, row.split())
                targets[int(cls)].append([(x - w / 2) * width, (y - h / 2) * height,
                                          (x + w / 2) * width, (y + h / 2) * height])
            if path.name.startswith("coco_"):
                groups["bed"] = 1
                if not targets[1]:
                    groups["coco_person"] = 0
            elif path.name.startswith("rf_"):
                groups["lying_person"] = 0
            else:
                raise ValueError(f"Unknown dataset source for {path}")
            per_image = [tensor[index] for tensor in outputs]
            fixed = decode(per_image, geometry, SCORE_THRESHOLD, MAX_DETECTIONS, exponents)
            ranked = decode(per_image, geometry, 0.01, 300)
            for group, cls in groups.items():
                gt = torch.tensor(targets[cls], dtype=torch.float32).reshape(-1, 4)
                items[group].append((len(gt), match(fixed, gt, class_ids[cls]),
                                     match(ranked, gt, class_ids[cls])))
    if set(items) != {"coco_person", "lying_person", "bed"}:
        raise ValueError(f"Incomplete validation data in {dataset / 'images' / split}")
    return {group: summarize(entries) for group, entries in items.items()}


def fp32_gate(candidate, official):
    return {
        group: (candidate[group]["recall"] >= official[group]["recall"]
                and candidate[group]["ap50"] >= official[group]["ap50"]
                and (group == "coco_person"
                     or candidate[group]["recall"] > official[group]["recall"]
                     or candidate[group]["ap50"] > official[group]["ap50"]))
        for group in official
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--v1", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    args = parser.parse_args()
    report = {
        "size": args.size,
        "split": args.split,
        "dataset": str(args.dataset.resolve()),
        "dataset_sha256": dataset_fingerprint(args.dataset, args.split),
        "weights": {},
    }
    for name, weights, class_ids in (
        ("official", args.official, (0, 59)),
        ("v1", args.v1, (0, 1)),
        ("candidate", args.candidate, (0, 1)),
    ):
        if weights is not None:
            report["weights"][name] = {
                "path": str(weights.resolve()),
                "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
            }
            report[name] = evaluate(raw_model(weights, args.device), args.dataset, args.size, args.device,
                                    class_ids=class_ids, batch_size=args.batch, split=args.split)
    if args.candidate:
        report["gate"] = fp32_gate(report["candidate"], report["official"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if args.candidate and not all(report["gate"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
