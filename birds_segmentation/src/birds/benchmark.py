from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .data import find_pairs, normalize, read_image
from .evaluation import evaluate_split


def build_input_batch(
    data_root: str | Path,
    split: str,
    size: int,
    batch_size: int,
    limit: int = 1000,
) -> np.ndarray:
    pairs = find_pairs(data_root, split)[:limit]
    images = []
    for image_path, _ in pairs[:batch_size]:
        image = read_image(image_path)
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
        images.append(normalize(image))
    return np.stack(images).astype(np.float32)


def time_callable(callable_, batch: np.ndarray, warmup: int, iterations: int) -> float:
    for _ in range(warmup):
        callable_(batch)
    start = time.perf_counter()
    for _ in range(iterations):
        callable_(batch)
    return (time.perf_counter() - start) / iterations


def measure_model(
    callable_,
    batch: np.ndarray,
    warmup: int,
    iterations: int,
    thread_count: int,
) -> dict[str, float]:
    seconds = time_callable(callable_, batch, warmup, iterations)
    images_per_second = batch.shape[0] / seconds
    return {
        "seconds_per_batch": seconds,
        "milliseconds_per_image": seconds / batch.shape[0] * 1000.0,
        "images_per_second": images_per_second,
        "threads": thread_count,
    }


def compare_on_val(
    torch_predict,
    onnx_predict,
    data_root: str | Path,
    size: int,
    threshold: float,
    limit: int,
) -> dict[str, float]:
    torch_metrics = evaluate_split(
        torch_predict, data_root, "val", size=size, threshold=threshold, limit=limit
    )
    onnx_metrics = evaluate_split(
        onnx_predict, data_root, "val", size=size, threshold=threshold, limit=limit
    )
    return {
        "images": torch_metrics["images"],
        "torch_mean_iou": torch_metrics["mean_iou"],
        "onnx_mean_iou": onnx_metrics["mean_iou"],
        "iou_delta": abs(torch_metrics["mean_iou"] - onnx_metrics["mean_iou"]),
    }


def torch_predictor(model: torch.nn.Module, device: str | torch.device):
    def predict(batch: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            tensor = torch.from_numpy(batch).to(device)
            return model(tensor).float().cpu().numpy()

    return predict
