"""Export a trained Ultralytics YOLO11n checkpoint (.pt) to ESP-DL INT8 (.espdl)
compatible with ESP-DL `dl::detect::yolo11PostProcessor` on ESP32-S3.

Output tensors match official ESP-DL YOLO11 models:
  input:  images  [1, imgsz, imgsz, 3] (NHWC in .espdl, NCHW in ONNX)
  output: box0, score0, box1, score1, box2, score2 (raw Conv outputs from cv2/cv3)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import onnx
import torch
import esp_ppq.lib as ppq_lib
from esp_ppq.api import QuantizationSettingFactory, espdl_quantize_onnx
from esp_ppq.api.espdl_interface import get_target_platform
from esp_ppq.executor import TorchExecutor
from esp_ppq.IR import QuantableOperation
from esp_ppq.parser.espdl.FlatBuffers.Dl.Model import Model as EspdlModel
from esp_ppq.parser.espdl.FlatBuffers.Dl.TensorDataType import TensorDataType
from esp_ppq.parser.espdl.FlatBuffers.Dl.TensorTypeAndShape import TensorTypeAndShape
from esp_ppq.parser.espdl.FlatBuffers.Dl.TypeInfoValue import TypeInfoValue
from esp_ppq.quantization.analyse import graphwise_error_analyse
from onnxsim import simplify
from torch.utils.data import DataLoader, Dataset
from evaluate_detector import (
    IMAGE_EXTS, OUTPUT_NAMES, SCORE_THRESHOLD, dataset_fingerprint, evaluate, fp32_gate, preprocess, raw_model,
)

V1_SENSITIVE_SNR = {
    "/model.10/m/m.0/ffn/ffn.1/conv/Conv": 0.6396,
    "/model.10/m/m.0/attn/MatMul": 0.3378,
    "/model.23/cv3.1/": 0.28,
    "/model.23/cv3.2/": 0.28,
}
SENSITIVE_SNR_LIMITS = {name: 0.70 * error for name, error in V1_SENSITIVE_SNR.items()}
MIXED_PRECISION_OPS = {"Conv", "MatMul", "Softmax", "Add", "Mul", "Reshape", "Transpose", "Split", "Slice"}


class CalibImageDataset(Dataset):
    def __init__(self, image_paths: list[Path], imgsz: int) -> None:
        self.image_paths = image_paths
        self.imgsz = imgsz

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return preprocess(self.image_paths[idx], self.imgsz)[0]


def export_espdl_onnx(weights_path: Path, onnx_path: Path, imgsz: int) -> Path:
    model = raw_model(weights_path, "cpu")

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
        output_names=OUTPUT_NAMES,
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


def verify_espdl(espdl_path: Path, size: int, classes: int = 2) -> dict[str, int]:
    buf = espdl_path.read_bytes()
    m = EspdlModel.GetRootAs(buf, 16)
    g = m.Graph()
    if g.InputLength() != 1 or g.OutputLength() != len(OUTPUT_NAMES):
        raise ValueError("Unexpected ESP-DL input or output count")
    expected = {"images": (1, size, size, 3)}
    for stage in range(3):
        side = size // (8 << stage)
        expected[f"box{stage}"] = (1, side, side, 64)
        expected[f"score{stage}"] = (1, side, side, classes)
    exponents = {}
    for value in [g.Input(0), *(g.Output(i) for i in range(g.OutputLength()))]:
        name = value.Name().decode()
        info = value.ValueInfoType()
        if name in exponents or info.ValueType() != TypeInfoValue.tensor_type:
            raise ValueError(f"Unexpected tensor descriptor for {name}")
        table = info.Value()
        tensor = TensorTypeAndShape()
        tensor.Init(table.Bytes, table.Pos)
        shape = tensor.Shape()
        dims = tuple(shape.Dim(i).Value().DimValue() for i in range(shape.DimLength()))
        if dims != expected.get(name) or tensor.ElemType() != TensorDataType.INT8:
            raise ValueError(f"Incompatible ESP-DL tensor {name}: shape={dims}, dtype={tensor.ElemType()}")
        if value.ExponentsLength() != 1:
            raise ValueError(f"Expected one quantization exponent for {name}")
        exponents[name] = value.Exponents(0)
    print(f"[Verify] {espdl_path.name} ({len(buf):,} bytes): {exponents}")
    return exponents


def calibration_images(dataset: Path, count: int) -> list[Path]:
    groups = defaultdict(list)
    images = sorted(image for image in (dataset / "images" / "train").iterdir()
                    if image.suffix.lower() in IMAGE_EXTS)

    def group_key(image: Path):
        labels = (dataset / "labels" / "train" / f"{image.stem}.txt").read_text(encoding="utf-8")
        classes = tuple(sorted({int(row.split()[0]) for row in labels.splitlines()}))
        return image.name.split("_", 1)[0], classes

    with ThreadPoolExecutor(max_workers=8) as pool:
        for image, key in zip(images, pool.map(group_key, images)):
            groups[key].append(image)
    rng = random.Random(42)
    for group in groups.values():
        rng.shuffle(group)
    selected = []
    while len(selected) < count and any(groups.values()):
        for group in groups.values():
            if group and len(selected) < count:
                selected.append(group.pop())
    if len(selected) != count:
        raise ValueError(f"Only {len(selected)} training images available for calibration")
    return selected


def check_simulation_exponents(graph, exponents: dict[str, int]) -> None:
    """Verify that TorchExecutor uses the exported INT8 output scales."""
    for name, output in graph.outputs.items():
        producer = output.source_op
        if not isinstance(producer, QuantableOperation):
            raise ValueError(f"Output {name} has no quantized producer")
        config = producer.output_quant_config[producer.outputs.index(output)].dominated_by
        if config.num_of_bits != 8 or config.scale.numel() != 1 or config.scale.item() != 2.0 ** exponents[name]:
            raise ValueError(f"TorchExecutor output {name} does not match the ESP-DL tensor scale")


def reference_scales(path: Path, nodes) -> dict[str, float]:
    graph = EspdlModel.GetRootAs(path.read_bytes(), 16).Graph()
    exponents = {
        value.Name().decode(): value.Exponents(0)
        for value in (graph.ValueInfo(i) for i in range(graph.ValueInfoLength()))
        if value.Name() and value.ExponentsLength() == 1
    }
    return {
        node.name: 2.0 ** exponents[node.output[0]]
        for node in nodes
        if node.op_type in ("Conv", "MatMul", "Add", "Concat")
        and node.output[0] in exponents and node.output[0] not in OUTPUT_NAMES
    }


@torch.inference_mode()
def calibrate_score_biases(graph, weights, dataloader, device, class_weights):
    """Match quantized score logits to FP32 around the firmware detection threshold."""
    names = OUTPUT_NAMES[1::2]
    fp32 = raw_model(weights, device)
    executor = TorchExecutor(graph=graph, device=device)
    threshold = math.log(SCORE_THRESHOLD / (1 - SCORE_THRESHOLD))
    residuals = defaultdict(list)
    for index, batch in enumerate(dataloader):
        batch = batch.to(device)
        reference = fp32(batch)[1::2]
        simulated = executor.forward(batch, output_names=names)
        for name, expected, actual in zip(names, reference, simulated):
            for cls in range(expected.shape[1]):
                wanted = expected[:, cls]
                near_threshold = (wanted >= threshold - 1.0) & (wanted <= threshold + 1.0)
                residuals[name, cls].append((wanted - actual[:, cls])[near_threshold].cpu())
        if index + 1 == 32:
            break
    corrections = {}
    for name in names:
        producer = graph.outputs[name].source_op
        bias = producer.inputs[2].value
        scale = producer.output_quant_config[0].dominated_by.scale.item()
        rounding_offset = (round(threshold / scale) + 0.5) * scale - threshold
        delta = []
        for cls in range(bias.numel()):
            values = torch.cat(residuals[name, cls])
            median = values.median().item() if values.numel() >= 16 else 0.0
            correction = max(-0.75, min(0.75, median + rounding_offset))
            delta.append(correction * class_weights[cls])
        bias.add_(bias.new_tensor(delta))
        producer.store_parameter_value()
        corrections[name] = delta
    return corrections


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLO11n .pt to ESP32-S3 INT8 .espdl")
    parser.add_argument("--weights", type=Path, required=True, help="Trained YOLO11n .pt path")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--fp32-report", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True, help="INT8 evaluation JSON under training/runs")
    parser.add_argument(
        "--out",
        type=Path,
        help="Output .espdl file path for a release run",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Target input size (640, 416, or 320)")
    parser.add_argument("--calib-images", type=int, default=96)
    parser.add_argument("--calibration", choices=("kl", "percentile", "minmax", "mse"), default="percentile")
    parser.add_argument("--equalization", action="store_true")
    parser.add_argument("--bias-correction-prefix", action="append", default=[],
                        help="Calibrate Conv biases in an ONNX operation prefix")
    parser.add_argument("--threshold-training-prefix", action="append", default=[],
                        help="Train power-of-two quantization thresholds in a prefix")
    parser.add_argument("--scale-reference", type=Path,
                        help="Reuse matched internal activation scales from an ESP-DL model")
    parser.add_argument("--score-bias-calibration", action="store_true",
                        help="Correct score biases near the firmware confidence threshold")
    parser.add_argument("--person-bias-weight", type=float, default=1.0,
                        help="Fraction of the estimated person score bias correction to apply")
    parser.add_argument("--bed-bias-weight", type=float, default=1.0,
                        help="Fraction of the estimated bed score bias correction to apply")
    parser.add_argument("--int16-prefix", action="append", default=[], help="ONNX operation prefix to dispatch to INT16")
    parser.add_argument("--int16-calibration", choices=("kl", "percentile", "minmax", "mse"),
                        help="Activation calibration for the matched INT16 operations")
    parser.add_argument("--score-exponent", type=int, nargs="+", choices=(-4, -3, -2),
                        help="One exponent for all score outputs, or three for score0 through score2")
    parser.add_argument("--tune-report", type=Path, help="Use a val FP32 report to tune INT8 without publishing")
    parser.add_argument("--device", type=str, default="cuda", help="Quantization device ('cuda' or 'cpu')")
    parser.add_argument("--target", type=str, default="esp32s3", help="ESP-DL target chip")
    args = parser.parse_args()

    if not args.tune_report and args.out is None:
        parser.error("--out is required for a release run")
    if args.score_exponent and len(args.score_exponent) not in (1, 3):
        parser.error("--score-exponent needs one or three values")
    if not all(0 <= value <= 1 for value in (args.person_bias_weight, args.bed_bias_weight)):
        parser.error("Score bias weights must be from 0 to 1")
    fp32 = json.loads(args.fp32_report.read_text(encoding="utf-8"))
    weights_sha256 = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    if (fp32["size"] != args.imgsz or fp32["split"] != "test"
            or Path(fp32["dataset"]) != args.dataset.resolve()
            or fp32.get("dataset_sha256") != dataset_fingerprint(args.dataset, "test")
            or fp32["weights"]["candidate"]["sha256"] != weights_sha256
            or not all(fp32_gate(fp32["candidate"], fp32["official"]).values())):
        raise SystemExit("FP32 holdout gate has not passed for this checkpoint, dataset and input size.")
    split = "test"
    if args.tune_report:
        validation = json.loads(args.tune_report.read_text(encoding="utf-8"))
        if (validation["size"] != args.imgsz or validation["split"] != "val"
                or validation["dataset_sha256"] != dataset_fingerprint(args.dataset, "val")
                or any(validation["weights"][name]["sha256"] != fp32["weights"][name]["sha256"]
                       for name in ("official", "candidate"))):
            parser.error("--tune-report must use the same weights and validation split")
        fp32 = validation
        split = "val"
    if args.calib_images < 8:
        parser.error("--calib-images must be at least 8")
    torch.manual_seed(42)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    onnx_path = args.report.with_suffix(".onnx")
    export_espdl_onnx(args.weights, onnx_path, args.imgsz)

    nodes = onnx.load(onnx_path).graph.node
    setting = QuantizationSettingFactory.espdl_setting()
    setting.equalization = args.equalization
    setting.quantize_activation_setting.calib_algorithm = args.calibration
    if args.bias_correction_prefix:
        bias_ops = [node.name for node in nodes if node.op_type == "Conv"
                    and any(node.name.startswith(prefix) for prefix in args.bias_correction_prefix)]
        if not bias_ops:
            parser.error("No Conv matched --bias-correction-prefix")
        setting.bias_correct = True
        setting.bias_correct_setting.interested_layers = bias_ops
        setting.bias_correct_setting.steps = 12
    if args.threshold_training_prefix:
        ops = [
            node.name for node in nodes if node.op_type in ("Conv", "MatMul")
            and any(node.name.startswith(prefix) for prefix in args.threshold_training_prefix)
            and not set(node.output).intersection(OUTPUT_NAMES)
        ]
        if not ops:
            parser.error("No internal Conv or MatMul matched --threshold-training-prefix")
        setting.tqt_optimization = True
        setting.tqt_optimization_setting.interested_layers = ops
        setting.tqt_optimization_setting.steps = 80
        setting.tqt_optimization_setting.lr = 5e-4
    int16_ops = set()
    for prefix in args.int16_prefix:
        matched = {
            node.name for node in nodes
            if node.name.startswith(prefix) and node.op_type in MIXED_PRECISION_OPS
            and not set(node.output).intersection(OUTPUT_NAMES)
        }
        if not matched:
            parser.error(f"No eligible internal operations matched {prefix}")
        int16_ops.update(matched)
    for name in sorted(int16_ops):
        setting.dispatching_table.append(name, get_target_platform(args.target, 16))
    if args.int16_calibration:
        setting.quantize_activation_setting.calib_algorithm_per_layer.update(
            dict.fromkeys(int16_ops, args.int16_calibration)
        )
        setting.quantize_parameter_setting.calib_algorithm_per_layer.update(dict.fromkeys(int16_ops, "minmax"))
    scales = reference_scales(args.scale_reference, nodes) if args.scale_reference else {}
    if args.scale_reference and not scales:
        parser.error("No internal activations match --scale-reference")
    for name in int16_ops:
        scales.pop(name, None)
    if args.score_exponent:
        values = args.score_exponent * 3 if len(args.score_exponent) == 1 else args.score_exponent
        scale_by_output = {f"score{stage}": 2.0 ** exponent for stage, exponent in enumerate(values)}
        scales.update({
            node.name: scale_by_output[name] for node in nodes for name in node.output if name in scale_by_output
        })
    if scales:
        setting.quant_config_modify = True
        setting.quant_config_modify_setting.custom_config = scales

    def collate_fn(batch: torch.Tensor) -> torch.Tensor:
        return batch.to(args.device)

    print(f"[ESP-PPQ] Selecting {args.calib_images} calibration images from the training split")
    selected = calibration_images(args.dataset, args.calib_images)
    dataloader = DataLoader(CalibImageDataset(selected, args.imgsz), batch_size=1)
    staged = args.report.with_name(f"{args.report.stem}_model.espdl")
    if args.out is not None and staged.resolve() == args.out.resolve():
        parser.error("--report and --out must use distinct paths")
    graph = espdl_quantize_onnx(
        onnx_import_file=str(onnx_path),
        espdl_export_file=str(staged),
        calib_dataloader=dataloader,
        calib_steps=len(selected),
        input_shape=[1, 3, args.imgsz, args.imgsz],
        target=args.target,
        num_of_bits=8,
        collate_fn=collate_fn,
        device=args.device,
        setting=setting,
        error_report=False,
        export_config=True,
        skip_export=args.score_bias_calibration,
    )
    score_biases = None
    if args.score_bias_calibration:
        score_biases = calibrate_score_biases(
            graph, args.weights, dataloader, args.device, (args.person_bias_weight, args.bed_bias_weight)
        )
        print(f"[ESP-PPQ] Score bias corrections {score_biases}")
        platform = get_target_platform(args.target, 8)
        ppq_lib.Exporter(platform=platform).export(file_path=str(staged), graph=graph, export_config=True)
    exponents = verify_espdl(staged, args.imgsz)
    check_simulation_exponents(graph, exponents)
    errors = graphwise_error_analyse(graph, args.device, dataloader, collate_fn)
    sensitive = {
        prefix: max((error for name, error in errors.items() if name.startswith(prefix)), default=None)
        for prefix in SENSITIVE_SNR_LIMITS
    }
    snr_passed = all(sensitive[prefix] is not None and sensitive[prefix] <= limit
                     for prefix, limit in SENSITIVE_SNR_LIMITS.items())
    score_passed = all(exponents[f"score{i}"] <= -2 for i in range(3))
    quantized = {}
    if snr_passed and score_passed:
        executor = TorchExecutor(graph=graph, device=args.device)
        quantized = evaluate(
            lambda x: executor.forward(x, output_names=OUTPUT_NAMES),
            args.dataset, args.imgsz, args.device, exponents=exponents, split=split,
        )
    detection_gate = {}
    for group, actual in quantized.items():
        candidate = fp32["candidate"][group]
        official = fp32["official"][group]
        detection_gate[group] = (
            all(actual[metric] >= max(candidate[metric], official[metric]) - 0.03 for metric in ("recall", "ap50"))
            and actual["precision"] >= candidate["precision"] - 0.05
            and (actual["median_tp_confidence"] or 0) >= (candidate["median_tp_confidence"] or 0) - 0.10
        )
    gate = {
        "detections": bool(detection_gate) and all(detection_gate.values()),
        "score_exponents": score_passed,
        "graphwise_snr": snr_passed,
    }
    report = {
        "size": args.imgsz,
        "split": split,
        "calibration": args.calibration,
        "calibration_images": [image.name for image in selected],
        "equalization": args.equalization,
        "bias_correction_prefixes": args.bias_correction_prefix,
        "threshold_training_prefixes": args.threshold_training_prefix,
        "scale_reference": str(args.scale_reference) if args.scale_reference else None,
        "int16_prefixes": args.int16_prefix,
        "int16_ops": sorted(int16_ops),
        "int16_calibration": args.int16_calibration,
        "score_exponent_override": args.score_exponent,
        "score_bias_corrections": score_biases,
        "exponents": exponents,
        "graphwise_snr": errors,
        "sensitive_snr": sensitive,
        "sensitive_snr_limits": SENSITIVE_SNR_LIMITS,
        "detection_gate": detection_gate,
        "gate": gate,
        "int8": quantized,
        "fp32_report": str((args.tune_report or args.fp32_report).resolve()),
        "sha256": hashlib.sha256(staged.read_bytes()).hexdigest(),
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"INT8 gate: {gate} | {args.report}")
    if not all(gate.values()):
        raise SystemExit("INT8 gate failed; candidate available only at the staging path.")
    if args.tune_report:
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    staged.replace(args.out)


if __name__ == "__main__":
    main()
