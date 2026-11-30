from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from .data import find_pairs, normalize, read_image, read_mask
from .metrics import mask_iou


@torch.inference_mode()
def evaluate_split(
    predict,
    data_root: str | Path,
    split: str = "val",
    size: int = 256,
    batch_size: int = 16,
    threshold: float = 0.5,
    limit: int | None = None,
) -> dict:
    pairs = find_pairs(data_root, split)
    if limit is not None:
        pairs = pairs[:limit]

    scores: list[float] = []
    image_paths: list[str] = []

    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]
        tensors = []
        targets = []
        sizes = []

        for image_path, mask_path in chunk:
            image = read_image(image_path)
            height, width = image.shape[:2]
            image = cv2.resize(
                image, (size, size), interpolation=cv2.INTER_LINEAR
            )
            tensors.append(normalize(image))
            targets.append(read_mask(mask_path))
            sizes.append((height, width))

        batch = np.stack(tensors)
        logits = predict(batch)
        probabilities = torch.sigmoid(torch.from_numpy(logits)).numpy()[:, 0]

        for probability, target, (height, width), (image_path, _) in zip(
            probabilities, targets, sizes, chunk
        ):
            probability = cv2.resize(
                probability, (width, height), interpolation=cv2.INTER_LINEAR
            )
            prediction = (probability >= threshold).astype(np.uint8)
            scores.append(mask_iou(prediction, target))
            image_paths.append(str(image_path))

    return {
        "split": split,
        "images": len(scores),
        "mean_iou": float(np.mean(scores)),
        "scores": scores,
        "paths": image_paths,
    }
