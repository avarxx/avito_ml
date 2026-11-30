from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def iou_per_image(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prediction = prediction.flatten(1).bool()
    target = target.flatten(1).bool()
    intersection = (prediction & target).sum(dim=1).float()
    union = (prediction | target).sum(dim=1).float()
    iou = intersection / union.clamp_min(1.0)
    empty = union == 0
    iou = torch.where(empty, torch.ones_like(iou), iou)
    return iou


def mask_iou(prediction: np.ndarray, target: np.ndarray) -> float:
    prediction = prediction.astype(bool)
    target = target.astype(bool)
    intersection = np.logical_and(prediction, target).sum()
    union = np.logical_or(prediction, target).sum()
    if union == 0:
        return 1.0
    return float(intersection) / float(union)


def mean_iou(predictions: list[np.ndarray], targets: list[np.ndarray]) -> float:
    scores = [mask_iou(prediction, target) for prediction, target in zip(predictions, targets)]
    return float(np.mean(scores))
