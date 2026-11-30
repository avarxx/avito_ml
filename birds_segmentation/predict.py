import argparse
from pathlib import Path

from src.birds.inference import load_checkpoint, predict_folder
from src.birds.utils import resolve_device

IMAGE_SIZE = 256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict bird masks for a folder")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--images-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", default=16, type=int)
    parser.add_argument("--threshold", default=0.5, type=float)
    parser.add_argument("--num-workers", default=0, type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    model, config, _ = load_checkpoint(args.checkpoint, device)
    size = int(config.data.size) if "data" in config else IMAGE_SIZE
    written = predict_folder(
        model,
        args.images_dir,
        args.output_dir,
        size=size,
        batch_size=args.batch_size,
        device=device,
        threshold=args.threshold,
        num_workers=args.num_workers,
    )
    print(f"saved {len(written)} masks to {args.output_dir}")


if __name__ == "__main__":
    main()
