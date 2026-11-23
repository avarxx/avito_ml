import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from experiment_utils import LABELS, save_json, select_ids


def main(root, data_root):
    root = Path(root)
    data_root = Path(data_root)
    reference = json.loads((root / "artifacts/reload_reference.json").read_text())
    device = torch.device(reference["device"])
    torch.set_num_threads(reference["num_threads"])
    torch.set_float32_matmul_precision("highest")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model_path = root / "artifacts/rubert_best"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, attn_implementation="eager", torch_dtype=torch.float32
    ).to(device).eval()
    assert [model.config.id2label[i] for i in range(3)] == LABELS
    validation = pd.read_json(data_root / "validation.jsonl", lines=True)
    protocol = json.loads((data_root / "protocol.json").read_text())
    row = select_ids(validation, [protocol["reload_validation_id"]]).iloc[0]
    assert row.id == reference["id"]
    tokens = tokenizer(row.text, truncation=True, max_length=128,
                       padding=True, return_tensors="pt").to(device)
    with torch.inference_mode():
        probs = model(**tokens).logits.softmax(-1).cpu().numpy()[0]
    predicted = LABELS[int(probs.argmax())]
    previous = np.array([reference["probabilities"][label] for label in LABELS])
    matched = bool(np.allclose(probs, previous, atol=1e-5, rtol=0))
    result = {"id": row.id, "device": str(device), "dtype": "float32",
              "old_label": reference["prediction"], "new_label": predicted,
              "probabilities": dict(zip(LABELS, map(float, probs))),
              "max_abs_difference": float(np.max(np.abs(probs - previous))),
              "atol": 1e-5, "rtol": 0,
              "passed": predicted == reference["prediction"] and matched}
    save_json(root / "results/reload_check.json", result)
    assert result["passed"], result
    print("Проверка повторной загрузки:", result, flush=True)

    rows = select_ids(validation, protocol["latency_validation_ids"])
    assert len(rows) == 256
    tokenized = tokenizer(rows.text.tolist(), truncation=True, max_length=128,
                          padding=False)

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()

    results = []
    for batch_size in [1, 2, 4, 8, 16]:

        batches = [tokenizer.pad(
            [{k: v[i] for k, v in tokenized.items()}
             for i in range(start, min(start + batch_size, len(rows)))],
            padding=True, return_tensors="pt"
        ).to(device) for start in range(0, len(rows), batch_size)]
        durations = []
        with torch.inference_mode():
            for batch in batches:
                model(**batch)
            synchronize()
            for repeat in range(3):
                synchronize()
                start_time = perf_counter()
                for batch in batches:
                    model(**batch)
                synchronize()
                durations.append(perf_counter() - start_time)
        median = float(np.median(durations))
        results.append({"batch_size": batch_size, "n": 256,
                        "device": str(device), "num_threads": torch.get_num_threads(),
                        "dtype": "float32", "seconds_1": durations[0],
                        "seconds_2": durations[1], "seconds_3": durations[2],
                        "median_seconds": median,
                        "reviews_per_second": 256 / median})
        print(results[-1], flush=True)
    pd.DataFrame(results).to_csv(root / "results/latency.csv", index=False)
    save_json(root / "results/benchmark_environment.json", {
        "platform": platform.platform(), "torch": torch.__version__,
        "device": str(device), "processor": platform.processor(),
        "cuda_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "num_threads": torch.get_num_threads(),
        "timed": "Only forward passes over 256 pre-tokenized, padded, device-resident reviews",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--data-root", default="data")
    args = parser.parse_args()
    main(args.root, args.data_root)
