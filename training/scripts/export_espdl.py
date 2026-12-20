"""Export a trained Ultralytics YOLO11n checkpoint (.pt) to ESP-DL INT8 (.espdl)
compatible with ESP-DL `dl::detect::yolo11PostProcessor` on ESP32-S3.

Output tensors match official ESP-DL YOLO11 models:
  input:  images  [1, imgsz, imgsz, 3] (NHWC in .espdl, NCHW in ONNX)
  output: box0, score0, box1, score1, box2, score2 (raw Conv outputs from cv2/cv3)
"""

from __future__ import annotations

import argparse
import types
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch
from esp_ppq.api import espdl_quantize_onnx
from esp_ppq.parser.espdl.FlatBuffers.Dl.Model import Model as EspdlModel
from onnxsim import simplify
from torch.utils.data import DataLoader, Dataset
from ultralytics import YOLO

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def letterbox_rgb(img_bgr: np.ndarray, size: int) -> np.ndarray:
    """Match ESP-DL ImagePreprocessor: RGB, letterbox pad=114, scale to [0, 1]."""
    h, w = img_bgr.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_x = (size - nw) // 2
    pad_y = (size - nh) // 2
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    chw = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    return chw


class CalibImageDataset(Dataset):
    def __init__(self, image_paths: list[Path], imgsz: int) -> None:
        self.image_paths = image_paths
        self.imgsz = imgsz

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = cv2.imread(str(self.image_paths[idx]))
        if img is None:
            return torch.zeros((3, self.imgsz, self.imgsz), dtype=torch.float32)
        return torch.from_numpy(letterbox_rgb(img, self.imgsz))


def _espdl_detect_forward(self, x: list[torch.Tensor]):
    """Return raw cv2 (box) and cv3 (score) feature maps for each stride stage."""
    outputs = []
    for i in range(self.nl):
        outputs.append(self.cv2[i](x[i]))
        outputs.append(self.cv3[i](x[i]))
    return tuple(outputs)


def export_espdl_onnx(weights_path: Path, onnx_path: Path, imgsz: int) -> Path:
    yolo = YOLO(str(weights_path))
    model = yolo.model.float().eval().cpu()
    if hasattr(model, "fuse"):
        model.fuse()

    detect_head = model.model[-1]
    detect_head.forward = types.MethodType(_espdl_detect_forward, detect_head)

    dummy = torch.zeros(1, 3, imgsz, imgsz, dtype=torch.float32)
    with torch.no_grad():
        sample_out = model(dummy)
    assert len(sample_out) == 6, f"Expected 6 head tensors, got {len(sample_out)}"
    print(f"[ONNX] Verified 6 head outputs for imgsz={imgsz}: {[tuple(t.shape) for t in sample_out]}")

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        opset_version=13,
        input_names=["images"],
        output_names=["box0", "score0", "box1", "score1", "box2", "score2"],
        do_constant_folding=True,
        dynamo=False,
    )

    loaded = onnx.load(str(onnx_path))
    sim_model, ok = simplify(loaded)
    if ok:
        onnx.save(sim_model, str(onnx_path))
        print(f"[ONNX] Simplified and saved -> {onnx_path}")
    else:
        print(f"[ONNX] Saved (onnxsim skipped) -> {onnx_path}")
    return onnx_path


def verify_espdl(espdl_path: Path) -> None:
    buf = espdl_path.read_bytes()
    m = EspdlModel.GetRootAs(buf, 16)
    g = m.Graph()
    inputs = [g.Input(i).Name().decode() for i in range(g.InputLength())]
    outputs = [g.Output(i).Name().decode() for i in range(g.OutputLength())]
    print(f"[Verify] {espdl_path.name} ({len(buf):,} bytes)")
    print(f"[Verify] inputs={inputs}")
    print(f"[Verify] outputs={outputs}")
    required = {"box0", "score0", "box1", "score1", "box2", "score2"}
    missing = required - set(outputs)
    if missing:
        raise RuntimeError(f"Exported .espdl is missing required outputs: {missing}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLO11n .pt to ESP32-S3 INT8 .espdl")
    parser.add_argument("--weights", type=Path, required=True, help="Trained YOLO11n .pt path")
    parser.add_argument(
        "--calib-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "datasets" / "wakeupsir_v1" / "images" / "val",
        help="Directory of calibration images",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output .espdl file path",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Target input size (640, 416, or 320)")
    parser.add_argument("--calib-images", type=int, default=64, help="Number of calibration images")
    parser.add_argument("--batch-size", type=int, default=1, help="Calibration batch size (must be 1 for static ONNX)")
    parser.add_argument("--device", type=str, default="cuda", help="Quantization device ('cuda' or 'cpu')")
    parser.add_argument("--target", type=str, default="esp32s3", help="ESP-DL target chip")
    args = parser.parse_args()

    onnx_path = args.weights.parent / f"{args.out.stem}.onnx"
    export_espdl_onnx(args.weights, onnx_path, args.imgsz)

    img_paths = sorted(p for p in args.calib_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not img_paths:
        raise FileNotFoundError(f"No calibration images found in {args.calib_dir}")
    # Deterministic evenly spaced sampling across COCO + Roboflow val images
    step = max(1, len(img_paths) // args.calib_images)
    selected = img_paths[::step][: args.calib_images]
    calib_steps = max(8, len(selected) // args.batch_size)
    print(f"[ESP-PPQ] Quantizing with {len(selected)} calibration images ({calib_steps} steps) on {args.device}...")

    dataset = CalibImageDataset(selected, args.imgsz)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"

    def collate_fn(batch: torch.Tensor) -> torch.Tensor:
        return batch.to(device)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    espdl_quantize_onnx(
        onnx_import_file=str(onnx_path),
        espdl_export_file=str(args.out),
        calib_dataloader=dataloader,
        calib_steps=calib_steps,
        input_shape=[1, 3, args.imgsz, args.imgsz],
        target=args.target,
        num_of_bits=8,
        collate_fn=collate_fn,
        device=device,
        error_report=True,
        export_config=True,
    )
    verify_espdl(args.out)


if __name__ == "__main__":
    main()
