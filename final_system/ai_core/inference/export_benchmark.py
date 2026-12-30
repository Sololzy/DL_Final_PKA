"""CLI helper to export YOLOv8 (.pt -> .onnx) and benchmark ONNX Runtime latency/FPS."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from final_system.ai_core.inference.onnx_pipeline import benchmark_callable


def export_yolo_onnx(weights_path: Path, imgsz: int = 640, opset: int = 12, dynamic: bool = False) -> Path:
    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    out = model.export(format="onnx", imgsz=imgsz, opset=opset, dynamic=dynamic, simplify=True)
    return Path(out)


def benchmark_onnx(model_path: Path, input_shape: tuple[int, ...], warmup: int, iterations: int) -> dict:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    dummy = np.random.default_rng(0).random(input_shape, dtype=np.float32)
    stats = benchmark_callable(lambda: sess.run(None, {input_name: dummy}), warmup=warmup, iterations=iterations)
    stats["model"] = str(model_path)
    stats["input_shape"] = list(input_shape)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    exp = sub.add_parser("export", help="Export YOLOv8 .pt weights to ONNX")
    exp.add_argument("--weights", type=Path, required=True)
    exp.add_argument("--imgsz", type=int, default=640)
    exp.add_argument("--opset", type=int, default=12)
    exp.add_argument("--dynamic", action="store_true")

    bm = sub.add_parser("benchmark", help="Benchmark an ONNX model on CPUExecutionProvider")
    bm.add_argument("--model", type=Path, required=True)
    bm.add_argument("--shape", type=int, nargs="+", default=[1, 3, 640, 640])
    bm.add_argument("--warmup", type=int, default=5)
    bm.add_argument("--iterations", type=int, default=50)
    bm.add_argument("--output", type=Path, default=None)

    args = parser.parse_args()
    if args.command == "export":
        out = export_yolo_onnx(args.weights, imgsz=args.imgsz, opset=args.opset, dynamic=args.dynamic)
        print(f"Exported ONNX model to: {out}")
    elif args.command == "benchmark":
        stats = benchmark_onnx(args.model, tuple(args.shape), args.warmup, args.iterations)
        text = json.dumps(stats, indent=2)
        print(text)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
