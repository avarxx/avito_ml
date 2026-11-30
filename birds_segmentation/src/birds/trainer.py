from __future__ import annotations

import math
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from .data import BirdDataset
from .losses import build_loss
from .metrics import iou_per_image
from .model import build_model
from .utils import (
    append_jsonl,
    count_parameters,
    resolve_device,
    save_config,
    save_json,
    set_seed,
)


class Trainer:
    def __init__(self, config, data_root: str | Path, runs_dir: str | Path = "runs"):
        self.config = config
        self.device = resolve_device(str(config.device))
        set_seed(int(config.seed))

        self.data_root = Path(data_root)
        self.run_dir = Path(runs_dir) / str(config.name)
        self.checkpoint_dir = self.run_dir / "checkpoints"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        size = int(config.data.size)
        augment = config.augmentation if bool(config.augmentation.enabled) else None
        self.train_dataset = BirdDataset(self.data_root, "train", size, augment=augment)
        self.val_dataset = BirdDataset(self.data_root, "val", size, augment=None)

        workers = int(config.data.num_workers)
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=int(config.data.batch_size),
            shuffle=True,
            num_workers=workers,
            drop_last=True,
            persistent_workers=workers > 0,
            prefetch_factor=2 if workers > 0 else None,
            pin_memory=self.device.type == "cuda",
        )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=int(config.data.val_batch_size),
            shuffle=False,
            num_workers=workers,
            persistent_workers=workers > 0,
            pin_memory=self.device.type == "cuda",
        )

        self.model = build_model(config.model).to(self.device)
        self.criterion = build_loss(config.loss)
        self.optimizer = self._build_optimizer()
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lr_lambda=self._lr_lambda
        )
        self.threshold = float(config.inference.threshold)
        self.writer = SummaryWriter(log_dir=str(self.run_dir / "tensorboard"))
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.best_iou = -1.0
        self.best_epoch = 0

    def _build_optimizer(self) -> torch.optim.Optimizer:
        encoder_parameters = list(self.model.encoder.parameters())
        encoder_ids = {id(parameter) for parameter in encoder_parameters}
        decoder_parameters = [
            parameter
            for parameter in self.model.parameters()
            if id(parameter) not in encoder_ids
        ]
        base_lr = float(self.config.train.lr)
        return torch.optim.AdamW(
            [
                {"params": decoder_parameters, "lr": base_lr},
                {
                    "params": encoder_parameters,
                    "lr": base_lr * float(self.config.train.encoder_lr_mult),
                },
            ],
            weight_decay=float(self.config.train.weight_decay),
        )

    def _lr_lambda(self, epoch: int) -> float:
        warmup = int(self.config.train.warmup_epochs)
        total = int(self.config.train.epochs)
        if warmup > 0 and epoch < warmup:
            return (epoch + 1) / warmup
        progress = (epoch - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))

    def _to_device(self, batch):
        images, masks = batch
        return images.to(self.device), masks.to(self.device)

    def _train_epoch(self) -> dict[str, float]:
        self.model.train()
        total_loss = 0.0
        total_iou = 0.0
        total_samples = 0

        for batch in self.train_loader:
            images, masks = self._to_device(batch)
            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(images)
            loss = self.criterion(logits, masks)
            loss.backward()
            self.optimizer.step()

            with torch.no_grad():
                prediction = torch.sigmoid(logits) >= self.threshold
                iou = iou_per_image(prediction, masks > 0.5)

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_iou += iou.sum().item()
            total_samples += batch_size

        return {
            "train_loss": total_loss / total_samples,
            "train_iou": total_iou / total_samples,
        }

    @torch.inference_mode()
    def validate(self) -> dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        total_iou = 0.0
        total_samples = 0

        for batch in self.val_loader:
            images, masks = self._to_device(batch)
            logits = self.model(images)
            loss = self.criterion(logits, masks)
            prediction = torch.sigmoid(logits) >= self.threshold
            iou = iou_per_image(prediction, masks > 0.5)

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_iou += iou.sum().item()
            total_samples += batch_size

        return {
            "val_loss": total_loss / total_samples,
            "val_iou": total_iou / total_samples,
        }

    def _checkpoint_payload(self, epoch: int, metrics: dict[str, float]) -> dict:
        return {
            "model": self.model.state_dict(),
            "config": OmegaConf.to_container(self.config, resolve=True),
            "epoch": epoch,
            "image_size": int(self.config.data.size),
            "encoder": str(self.config.model.encoder),
            "val_iou": float(metrics["val_iou"]),
        }

    def fit(self) -> dict[str, float]:
        save_config(self.config, self.run_dir / "config.yaml")
        if self.metrics_path.exists():
            self.metrics_path.unlink()

        epochs = int(self.config.train.epochs)
        start = time.time()

        for epoch in range(1, epochs + 1):
            epoch_start = time.time()
            train_metrics = self._train_epoch()
            val_metrics = self.validate()
            learning_rate = self.optimizer.param_groups[0]["lr"]
            self.scheduler.step()

            record = {
                "epoch": epoch,
                "lr": learning_rate,
                **train_metrics,
                **val_metrics,
                "epoch_time": time.time() - epoch_start,
            }
            append_jsonl(self.metrics_path, record)
            for name, value in record.items():
                if isinstance(value, (int, float)):
                    self.writer.add_scalar(name, value, epoch)

            print(
                f"epoch {epoch:02d}/{epochs} "
                f"train_loss {record['train_loss']:.4f} "
                f"train_iou {record['train_iou']:.4f} "
                f"val_loss {record['val_loss']:.4f} "
                f"val_iou {record['val_iou']:.4f} "
                f"lr {learning_rate:.2e} "
                f"{record['epoch_time']:.0f}s",
                flush=True,
            )

            if record["val_iou"] > self.best_iou:
                self.best_iou = record["val_iou"]
                self.best_epoch = epoch
                torch.save(
                    self._checkpoint_payload(epoch, record),
                    self.checkpoint_dir / "best.pt",
                )

            if bool(self.config.train.save_last):
                torch.save(
                    self._checkpoint_payload(epoch, record),
                    self.checkpoint_dir / "last.pt",
                )

        elapsed = time.time() - start
        summary = {
            "name": str(self.config.name),
            "best_val_iou": self.best_iou,
            "best_epoch": self.best_epoch,
            "epochs": epochs,
            "train_seconds": elapsed,
            "parameters": count_parameters(self.model),
            "device": str(self.device),
            "image_size": int(self.config.data.size),
            "encoder": str(self.config.model.encoder),
        }
        save_json(self.run_dir / "summary.json", summary)
        self.writer.close()
        print(
            f"best val_iou {self.best_iou:.4f} at epoch {self.best_epoch}, "
            f"total {elapsed / 60:.1f} min",
            flush=True,
        )
        return summary
