import argparse
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from src.birds.benchmark import (
    build_input_batch,
    compare_on_val,
    measure_model,
    torch_predictor,
)
from src.birds.inference import load_checkpoint
from src.birds.utils import save_json


class OnnxPredictor:
    def __init__(self, path: str | Path, threads: int) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(threads)
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        return self.session.run([self.output_name], {self.input_name: batch})[0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark PyTorch vs ONNX Runtime")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--quantized", default=None, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--batch-size", default=8, type=int)
    parser.add_argument("--iterations", default=20, type=int)
    parser.add_argument("--warmup", default=3, type=int)
    parser.add_argument("--threads", default=min(8, os.cpu_count() or 1), type=int)
    parser.add_argument("--iou-limit", default=200, type=int)
    parser.add_argument("--threshold", default=0.5, type=float)
    parser.add_argument("--output", default=Path("runs/benchmark.json"), type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    threads = int(args.threads)
    torch.set_num_threads(threads)
    onnx_predictor = OnnxPredictor(args.onnx, threads)
    model, config, _ = load_checkpoint(args.checkpoint, "cpu")
    torch_predict = torch_predictor(model, "cpu")
    size = int(config.data.size)

    batch = build_input_batch(args.data_root, "val", size, args.batch_size)
    torch_stats = measure_model(
        torch_predict, batch, args.warmup, args.iterations, threads
    )
    onnx_stats = measure_model(
        onnx_predictor, batch, args.warmup, args.iterations, threads
    )

    accelerated_predictor = onnx_predictor
    accelerated_stats = onnx_stats
    quantized_stats = None
    if args.quantized is not None:
        quantized_predictor = OnnxPredictor(args.quantized, threads)
        quantized_stats = measure_model(
            quantized_predictor, batch, args.warmup, args.iterations, threads
        )
        accelerated_predictor = quantized_predictor
        accelerated_stats = quantized_stats

    speedup = torch_stats["seconds_per_batch"] / accelerated_stats["seconds_per_batch"]
    iou_stats = compare_on_val(
        torch_predict,
        accelerated_predictor,
        args.data_root,
        size=size,
        threshold=args.threshold,
        limit=int(args.iou_limit),
    )

    payload = {
        "checkpoint": str(args.checkpoint),
        "onnx": str(args.onnx),
        "quantized": str(args.quantized) if args.quantized is not None else None,
        "image_size": size,
        "batch_size": args.batch_size,
        "iterations": args.iterations,
        "warmup": args.warmup,
        "threads": threads,
        "pytorch": torch_stats,
        "onnx_fp32": onnx_stats,
        "onnx_int8": quantized_stats,
        "speedup": speedup,
        "val": iou_stats,
    }
    save_json(args.output, payload)

    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
