from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

from .data import find_images, normalize, read_image
from .model import build_model


class ImageDataset(Dataset):
    def __init__(self, root: str | Path, size: int = 256) -> None:
        self.source_root, self.paths = find_images(root)
        self.size = int(size)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        path = self.paths[index]
        image = read_image(path)
        height, width = image.shape[:2]
        image = cv2.resize(
            image, (self.size, self.size), interpolation=cv2.INTER_LINEAR
        )
        tensor = torch.from_numpy(normalize(image))
        return tensor, str(path), (height, width)


def collate_inference(batch):
    images = torch.stack([item[0] for item in batch])
    paths = [item[1] for item in batch]
    sizes = [item[2] for item in batch]
    return images, paths, sizes


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = OmegaConf.create(checkpoint["config"])
    model_config = OmegaConf.create(OmegaConf.to_container(config.model, resolve=True))
    model_config.pretrained = False
    model = build_model(model_config)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model, config, checkpoint


@torch.inference_mode()
def predict_folder(
    model: torch.nn.Module,
    images_dir: str | Path,
    output_dir: str | Path,
    size: int = 256,
    batch_size: int = 16,
    device: str | torch.device = "cpu",
    threshold: float = 0.5,
    num_workers: int = 0,
) -> list[Path]:
    dataset = ImageDataset(images_dir, size)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_inference,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for images, paths, sizes in loader:
        logits = model(images.to(device))
        probabilities = torch.sigmoid(logits.float()).cpu().numpy()[:, 0]

        for probability, path, (height, width) in zip(probabilities, paths, sizes):
            mask = cv2.resize(
                probability, (width, height), interpolation=cv2.INTER_LINEAR
            )
            mask = (mask >= threshold).astype(np.uint8) * 255
            relative_path = Path(path).relative_to(dataset.source_root).with_suffix(
                ".png"
            )
            destination = output_dir / relative_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(destination), mask)
            written.append(destination)

    return written
