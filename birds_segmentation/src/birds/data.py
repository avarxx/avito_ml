from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def find_pairs(data_root: str | Path, split: str) -> list[tuple[Path, Path]]:
    image_root = Path(data_root) / split / "images"
    mask_root = Path(data_root) / split / "gt"
    if not image_root.is_dir():
        raise FileNotFoundError(f"images directory not found: {image_root}")

    pairs: list[tuple[Path, Path]] = []
    for image_path in sorted(image_root.rglob("*")):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        mask_path = (mask_root / image_path.relative_to(image_root)).with_suffix(".png")
        if mask_path.is_file():
            pairs.append((image_path, mask_path))

    if not pairs:
        raise RuntimeError(f"no image/mask pairs found under {image_root}")
    return pairs


def find_images(root: str | Path) -> tuple[Path, list[Path]]:
    root = Path(root)
    image_root = root / "images" if (root / "images").is_dir() else root
    if not image_root.is_dir():
        raise FileNotFoundError(f"image directory not found: {root}")

    paths = [
        path
        for path in sorted(image_root.rglob("*"))
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not paths:
        raise RuntimeError(f"no images found under {image_root}")
    return image_root, paths


def read_image(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read_mask(path: str | Path) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise ValueError(f"cannot read mask: {path}")
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    return (mask > 127).astype(np.uint8)


def resize_image(image: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)


def normalize(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32) / 255.0
    image = (image - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(image.transpose(2, 0, 1))


def color_jitter(image: np.ndarray, strength: float, rng: np.random.Generator) -> np.ndarray:
    image = image.astype(np.float32)
    brightness = 1.0 + rng.uniform(-strength, strength)
    contrast = 1.0 + rng.uniform(-strength, strength)
    saturation = 1.0 + rng.uniform(-strength, strength)

    image = image * brightness
    mean = image.mean(axis=(0, 1), keepdims=True)
    image = (image - mean) * contrast + mean
    gray = image[..., 0] * 0.299 + image[..., 1] * 0.587 + image[..., 2] * 0.114
    image = gray[..., None] + (image - gray[..., None]) * saturation
    return np.clip(image, 0, 255).astype(np.uint8)


def augment_pair(
    image: np.ndarray,
    mask: np.ndarray,
    size: int,
    config,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    crop_scale = rng.uniform(*config.crop_scale)
    crop_size = int(round(min(height, width) * crop_scale))
    crop_size = max(16, min(crop_size, min(height, width)))

    top = int(rng.integers(0, height - crop_size + 1))
    left = int(rng.integers(0, width - crop_size + 1))
    image = image[top : top + crop_size, left : left + crop_size]
    mask = mask[top : top + crop_size, left : left + crop_size]

    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)

    if rng.random() < float(config.horizontal_flip):
        image = image[:, ::-1]
        mask = mask[:, ::-1]

    if float(config.rotation) > 0:
        angle = float(rng.uniform(-config.rotation, config.rotation))
        center = (size / 2.0, size / 2.0)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        image = cv2.warpAffine(
            image,
            matrix,
            (size, size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        mask = cv2.warpAffine(
            mask,
            matrix,
            (size, size),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    if float(config.color_jitter) > 0:
        image = color_jitter(image, float(config.color_jitter), rng)

    if float(config.blur) > 0 and rng.random() < float(config.blur):
        kernel = int(rng.choice([3, 5]))
        image = cv2.GaussianBlur(image, (kernel, kernel), 0)

    return np.ascontiguousarray(image), np.ascontiguousarray(mask)


class BirdDataset(Dataset):
    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        size: int = 256,
        augment=None,
    ) -> None:
        self.pairs = find_pairs(data_root, split)
        self.size = int(size)
        self.augment = augment
        self.rng: np.random.Generator | None = None

    def __len__(self) -> int:
        return len(self.pairs)

    def _get_rng(self) -> np.random.Generator:
        if self.rng is None:
            worker = torch.utils.data.get_worker_info()
            seed = torch.initial_seed() if worker is not None else 0
            self.rng = np.random.default_rng(seed)
        return self.rng

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path, mask_path = self.pairs[index]
        image = read_image(image_path)
        mask = read_mask(mask_path)

        if self.augment is not None:
            image, mask = augment_pair(
                image, mask, self.size, self.augment, self._get_rng()
            )
        else:
            image = resize_image(image, self.size)
            mask = cv2.resize(
                mask, (self.size, self.size), interpolation=cv2.INTER_NEAREST
            )

        image_tensor = torch.from_numpy(normalize(image))
        mask_tensor = torch.from_numpy(mask.astype(np.float32)[None])
        return image_tensor, mask_tensor
