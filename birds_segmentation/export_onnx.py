import argparse
from pathlib import Path

import torch

from src.birds.inference import load_checkpoint
from src.birds.utils import resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export model to ONNX")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--size", default=None, type=int)
    parser.add_argument("--opset", default=17, type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device("cpu")
    model, config, _ = load_checkpoint(args.checkpoint, device)
    size = args.size or int(config.data.size)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    dummy = torch.randn(1, 3, size, size)
    try:
        torch.onnx.export(
            model,
            dummy,
            str(args.output),
            input_names=["images"],
            output_names=["logits"],
            opset_version=args.opset,
            dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
            do_constant_folding=True,
            dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            model,
            dummy,
            str(args.output),
            input_names=["images"],
            output_names=["logits"],
            opset_version=args.opset,
            dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
            do_constant_folding=True,
        )
    print(f"exported {args.output} ({size}x{size}, opset {args.opset})")


if __name__ == "__main__":
    main()
