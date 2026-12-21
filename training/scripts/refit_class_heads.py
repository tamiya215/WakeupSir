"""Fit a small classification correction using frozen YOLO11n features."""

import argparse
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import random

import torch
from torch import nn
from torchvision.ops import box_iou

from evaluate_detector import preprocess, raw_model


def sample_images(dataset: Path):
    images = sorted((dataset / "images/train").glob("*.jpg"))
    rf = [image for image in images if image.name.startswith("rf_")]
    coco = defaultdict(list)
    for image in images:
        if image.name.startswith("coco_"):
            labels = dataset / "labels/train" / f"{image.stem}.txt"
            coco[any(line.startswith("1 ") for line in labels.read_text(encoding="utf-8").splitlines())].append(image)
    rng = random.Random(42)
    selected = rf + rng.sample(coco[False], 1100) + rng.sample(coco[True], 1100)
    rng.shuffle(selected)
    return selected


def labels_for(dataset, path, geometry, device):
    _, _, width, height, pad_x, pad_y = geometry
    labels = defaultdict(list)
    for line in (dataset / "labels/train" / f"{path.stem}.txt").read_text(encoding="utf-8").splitlines():
        cls, x, y, w, h = map(float, line.split())
        labels[int(cls)].append(((x - w / 2) * width + pad_x, (y - h / 2) * height + pad_y,
                                 (x + w / 2) * width + pad_x, (y + h / 2) * height + pad_y))
    return {cls: torch.tensor(boxes, device=device) for cls, boxes in labels.items()}


def box_grid(box, stage):
    _, side, _ = box.shape
    stride = 8 << stage
    coordinates = torch.arange(side, device=box.device)
    y, x = torch.meshgrid(coordinates, coordinates, indexing="ij")
    centers = (torch.stack((x, y), dim=-1).reshape(-1, 2) + 0.5) * stride
    weights = torch.arange(16, device=box.device, dtype=box.dtype)
    distance = (box.reshape(4, 16, -1).permute(2, 0, 1).softmax(dim=-1) @ weights) * stride
    return torch.cat((centers - distance[:, :2], centers + distance[:, 2:]), dim=1)


@torch.inference_mode()
def collect(model, dataset, device, class_ids):
    features = {}
    hooks = []
    for stage, head in enumerate(model.model[-1].cv3):
        hooks.append(head[-1].register_forward_pre_hook(
            lambda module, args, stage=stage: features.__setitem__(stage, args[0])
        ))
    images = sample_images(dataset)
    observations = defaultdict(list)
    batch_size = 6
    for start in range(0, len(images), batch_size):
        paths = images[start:start + batch_size]
        size = 640 if (start // batch_size) % 2 == 0 else 416
        samples = [preprocess(path, size) for path in paths]
        outputs = model(torch.stack([tensor for tensor, _ in samples]).to(device))
        for image_idx, (path, (_, geometry)) in enumerate(zip(paths, samples)):
            targets = labels_for(dataset, path, geometry, device)
            lying = path.name.startswith("rf_")
            for stage in range(3):
                boxes = box_grid(outputs[2 * stage][image_idx], stage)
                feature = features[stage][image_idx].flatten(1).T
                for cls, official_cls in enumerate(class_ids):
                    if lying and cls == 1:
                        continue
                    score = outputs[2 * stage + 1][image_idx, official_cls].flatten()
                    top = score.topk(24).indices
                    if cls in targets:
                        iou = box_iou(boxes, targets[cls])
                        top = torch.cat((top, iou.topk(4, dim=0).indices.flatten())).unique()
                        positive = iou[top].amax(dim=1) >= 0.5
                    else:
                        positive = torch.zeros_like(top, dtype=torch.bool)
                    observations[stage, cls].append((
                        feature[top].cpu(), score[top].cpu(), positive.cpu(), lying
                    ))
        if start % 600 == 0:
            print(f"Frozen features: {start}/{len(images)}", flush=True)
    for hook in hooks:
        hook.remove()
    return observations


def regress(observations, strength, device):
    fitted = {}
    for (stage, cls), rows in observations.items():
        x = torch.cat([row[0] for row in rows]).to(device)
        score = torch.cat([row[1] for row in rows]).to(device)
        positive = torch.cat([row[2] for row in rows]).to(device)
        lying = torch.cat([torch.full_like(row[2], row[3]) for row in rows]).to(device)
        x = torch.cat((x, torch.ones_like(x[:, :1])), dim=1)
        raise_score = (0.15 - score).clamp(0, 1.1)
        lower_score = -(score + 0.7).clamp(0, 0.75)
        desired = torch.where(positive, raise_score, lower_score)
        # Preserve the official classifier on COCO while letting labeled RF targets move.
        desired *= torch.where(lying, 1.0, 0.35)
        weight = torch.where(positive, 3.0, 1.0)
        regularizer = torch.eye(x.shape[1], device=device) * (250 + len(x) * 0.003)
        delta = torch.linalg.solve(x.T @ (x * weight[:, None]) + regularizer, x.T @ (desired * weight))
        fitted[stage, cls] = delta * strength
    return fitted


def make_candidate(model, correction, class_ids):
    candidate = deepcopy(model).cpu()
    head = candidate.model[-1]
    del head.forward
    for stage, branch in enumerate(head.cv3):
        original = branch[-1]
        replacement = nn.Conv2d(original.in_channels, 2, kernel_size=1)
        with torch.no_grad():
            replacement.weight.copy_(original.weight[list(class_ids)])
            replacement.bias.copy_(original.bias[list(class_ids)])
            for cls in range(len(class_ids)):
                delta = correction[stage, cls].cpu()
                replacement.weight[cls, :, 0, 0] += delta[:-1]
                replacement.bias[cls] += delta[-1]
        branch[-1] = replacement
    head.nc = 2
    head.no = 2 + head.reg_max * 4
    candidate.names = {0: "person", 1: "bed"}
    candidate.yaml["nc"] = 2
    return candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--official", type=Path, help="Official COCO checkpoint")
    source.add_argument("--weights", type=Path, help="Checkpoint with person and bed classes")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--strength", type=float, default=1.5)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    model = raw_model(args.weights or args.official, args.device)
    class_ids = tuple(next(index for index, name in model.names.items() if name == label)
                      for label in ("person", "bed"))
    observations = collect(model, args.dataset, args.device, class_ids)
    candidate = make_candidate(model, regress(observations, args.strength, args.device), class_ids)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": candidate.half(), "train_args": candidate.args}, args.out)


if __name__ == "__main__":
    main()
