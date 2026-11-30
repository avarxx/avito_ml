import argparse
from pathlib import Path

from src.birds.evaluation import evaluate_split
from src.birds.inference import load_checkpoint
from src.birds.utils import resolve_device, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate checkpoint on a split")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--split", default="val")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", default=16, type=int)
    parser.add_argument("--threshold", default=0.5, type=float)
    parser.add_argument("--output", default=None, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    model, config, checkpoint = load_checkpoint(args.checkpoint, device)
    size = int(config.data.size)

    def predict(batch):
        import torch

        with torch.inference_mode():
            tensor = torch.from_numpy(batch).to(device)
            return model(tensor).float().cpu().numpy()

    metrics = evaluate_split(
        predict,
        args.data_root,
        split=args.split,
        size=size,
        batch_size=args.batch_size,
        threshold=args.threshold,
    )
    print(f"split: {metrics['split']}")
    print(f"images: {metrics['images']}")
    print(f"mean IoU: {metrics['mean_iou']:.4f}")
    print(f"checkpoint val IoU: {checkpoint.get('val_iou', float('nan')):.4f}")

    if args.output is not None:
        payload = {
            "split": metrics["split"],
            "images": metrics["images"],
            "mean_iou": metrics["mean_iou"],
            "checkpoint": str(args.checkpoint),
            "threshold": args.threshold,
            "image_size": size,
        }
        save_json(args.output, payload)
        print(f"saved metrics to {args.output}")


if __name__ == "__main__":
    main()
