import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

LABELS = ["negative", "neutral", "positive"]
INVALID = "__invalid__"


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    allow_nan=False).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalize_text(text):
    return " ".join(text.lower().replace("ё", "е").split())


def parse_label(raw):
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError(value)

    try:
        obj = json.loads(raw, object_pairs_hook=unique_object,
                         parse_constant=invalid_constant)
    except (TypeError, ValueError):
        return INVALID
    if (type(obj) is dict and set(obj) == {"label"}
            and type(obj["label"]) is str and obj["label"] in LABELS):
        return obj["label"]
    return INVALID


def macro_f1(true, pred):
    return float(f1_score(true, pred, labels=LABELS,
                          average="macro", zero_division=0))


def generator_metrics(frame):
    valid = frame["prediction"].isin(LABELS)
    return {
        "n": len(frame),
        "macro_f1": macro_f1(frame.label, frame.prediction),
        "macro_f1_valid": (macro_f1(frame.loc[valid, "label"],
                                    frame.loc[valid, "prediction"]) if valid.any() else None),
        "valid_fraction": float(valid.mean()),
        "invalid_count": int((~valid).sum()),
    }


def review_metrics(true, negative_probability, threshold):
    actual = np.asarray(true) == "negative"
    sent = np.asarray(negative_probability) >= threshold
    tp = int((actual & sent).sum())
    fp = int((~actual & sent).sum())
    fn = int((actual & ~sent).sum())
    return {"threshold": float(threshold), "sent": int(sent.sum()),
            "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else 0.0}


def choose_threshold(table):
    eligible = table[table.sent > 0].copy()
    if eligible.empty:
        return None, "no_candidates"
    good = eligible[eligible.precision >= 0.80]
    if not good.empty:
        row = good.sort_values(["recall", "threshold"], ascending=False).iloc[0]
        return float(row.threshold), "precision_at_least_0.80"
    row = eligible.sort_values(["precision", "recall", "threshold"],
                               ascending=False).iloc[0]
    return float(row.threshold), "fallback_max_precision"


def select_ids(frame, ids):
    ids = list(ids)
    assert frame.id.is_unique and len(ids) == len(set(ids))
    assert set(ids) <= set(frame.id), "В выборке нет части ID протокола"
    selected = frame.set_index("id").loc[ids].reset_index()
    assert selected.id.tolist() == ids
    return selected


def save_predictions(frame, predictions, probabilities, path):
    result = frame[["id", "text", "label"]].copy()
    result["prediction"] = list(predictions)
    if probabilities is not None:
        assert probabilities.shape == (len(frame), len(LABELS))
        for i, label in enumerate(LABELS):
            result[f"p_{label}"] = probabilities[:, i]
    result.to_json(path, orient="records", lines=True, force_ascii=False)
    return result
