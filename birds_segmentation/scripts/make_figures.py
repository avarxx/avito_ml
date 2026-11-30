import argparse
from pathlib import Path

from src.birds.benchmark import torch_predictor
from src.birds.evaluation import evaluate_split
from src.birds.inference import load_checkpoint
from src.birds.plots import (
    plot_experiments,
    plot_iou_histogram,
    plot_predictions,
    plot_training_curves,
)
from src.birds.utils import resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build report figures")
    parser.add_argument("--runs-dir", default=Path("runs"), type=Path)
    parser.add_argument("--checkpoint", default=Path("weights/unet_best.pt"), type=Path)
    parser.add_argument("--data-root", default=Path("data"), type=Path)
    parser.add_argument("--output-dir", default=Path("report_assets"), type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for run_dir in sorted(args.runs_dir.iterdir()):
        metrics_path = run_dir / "metrics.jsonl"
        if metrics_path.is_file():
            output_path = args.output_dir / f"{run_dir.name}_curves.png"
            plot_training_curves(metrics_path, output_path)
            print(f"saved {output_path}")

    scores = plot_experiments(args.runs_dir, args.output_dir / "experiments.png")
    print(f"experiments: {scores}")
    print(f"saved {args.output_dir / 'experiments.png'}")

    if args.checkpoint.is_file():
        plot_predictions(
            args.checkpoint,
            args.data_root,
            args.output_dir / "predictions.png",
        )
        print(f"saved {args.output_dir / 'predictions.png'}")

        device = resolve_device("auto")
        model, config, _ = load_checkpoint(args.checkpoint, device)
        metrics = evaluate_split(
            torch_predictor(model, device),
            args.data_root,
            "val",
            size=int(config.data.size),
            threshold=float(config.inference.threshold),
        )
        plot_iou_histogram(metrics["scores"], args.output_dir / "val_iou_hist.png")
        print(f"saved {args.output_dir / 'val_iou_hist.png'}")


if __name__ == "__main__":
    main()
