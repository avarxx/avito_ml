from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
import numpy as np
import torch

from .data import find_pairs, normalize, read_image, read_mask
from .inference import load_checkpoint


def plot_training_curves(metrics_path: str | Path, output_path: str | Path) -> None:
    import json

    records = []
    with open(metrics_path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if not records:
        raise ValueError(f"no metrics in {metrics_path}")

    epochs = [record["epoch"] for record in records]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [record["train_loss"] for record in records], label="train")
    axes[0].plot(epochs, [record["val_loss"] for record in records], label="val")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    axes[1].plot(epochs, [record["train_iou"] for record in records], label="train")
    axes[1].plot(epochs, [record["val_iou"] for record in records], label="val")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("IoU")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    figure.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_experiments(runs_dir: str | Path, output_path: str | Path) -> dict[str, float]:
    import json

    runs_dir = Path(runs_dir)
    summaries = {}
    for run_dir in sorted(runs_dir.iterdir()):
        summary_path = run_dir / "summary.json"
        if summary_path.is_file():
            with open(summary_path, encoding="utf-8") as handle:
                summaries[run_dir.name] = json.load(handle)

    if not summaries:
        raise RuntimeError(f"no summaries found under {runs_dir}")

    names = list(summaries)
    values = [summaries[name]["best_val_iou"] for name in names]
    figure, axis = plt.subplots(figsize=(8, 4))
    bars = axis.bar(names, values, color="#4c72b0")
    axis.set_ylabel("best val IoU")
    axis.set_ylim(0.0, 1.0)
    axis.grid(axis="y", alpha=0.3)
    for bar, value in zip(bars, values):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.01,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axis.tick_params(axis="x", labelsize=9)
    figure.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return {name: float(summaries[name]["best_val_iou"]) for name in names}


@torch.inference_mode()
def plot_predictions(
    checkpoint: str | Path,
    data_root: str | Path,
    output_path: str | Path,
    size: int | None = None,
    device: str = "auto",
    samples: int = 4,
    seed: int = 7,
) -> None:
    from .utils import resolve_device

    device = resolve_device(device)
    model, config, _ = load_checkpoint(checkpoint, device)
    size = size or int(config.data.size)
    threshold = float(config.inference.threshold)

    pairs = find_pairs(data_root, "val")
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(pairs), size=min(samples, len(pairs)), replace=False)

    figure, axes = plt.subplots(len(indices), 3, figsize=(9, 3 * len(indices)))
    if len(indices) == 1:
        axes = axes[None, :]

    for row, index in enumerate(indices):
        image_path, mask_path = pairs[int(index)]
        image = read_image(image_path)
        target = read_mask(mask_path)
        height, width = image.shape[:2]

        resized = read_image(image_path)
        resized = torch.from_numpy(
            normalize(
                cv2.resize(resized, (size, size), interpolation=cv2.INTER_LINEAR)
            )
        )[None].to(device)
        probability = torch.sigmoid(model(resized).float()).cpu().numpy()[0, 0]
        probability = cv2.resize(
            probability, (width, height), interpolation=cv2.INTER_LINEAR
        )
        prediction = (probability >= threshold).astype(np.uint8)

        overlay = image.copy()
        selected = prediction > 0
        overlay[selected] = (
            overlay[selected].astype(np.float32) * 0.55
            + np.array([220.0, 40.0, 40.0]) * 0.45
        ).astype(np.uint8)

        axes[row, 0].imshow(image)
        axes[row, 0].set_title("image")
        axes[row, 1].imshow(target, cmap="gray")
        axes[row, 1].set_title("ground truth")
        axes[row, 2].imshow(overlay)
        axes[row, 2].set_title("prediction")
        for axis in axes[row]:
            axis.axis("off")

    figure.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)

def plot_iou_histogram(scores, output_path: str | Path, bins: int = 40) -> None:
    figure, axis = plt.subplots(figsize=(7, 3))
    axis.hist(scores, bins=bins, range=(0.0, 1.0))
    axis.set_xlabel("IoU per image")
    axis.set_ylabel("images")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
