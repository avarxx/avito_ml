import argparse
from pathlib import Path

from src.birds.trainer import Trainer
from src.birds.utils import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train bird segmentation model")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--runs-dir", default=Path("runs"), type=Path)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.device is not None:
        config.device = args.device
    trainer = Trainer(config, args.data_root, args.runs_dir)
    trainer.fit()


if __name__ == "__main__":
    main()
