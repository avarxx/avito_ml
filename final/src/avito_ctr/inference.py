"""Load a trusted local checkpoint and emit row-aligned probabilities."""
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, log_loss
from .dataset import Dataset
from .models import load_ranker
from .utils import write_json, sha256, validate_cache_data

@torch.no_grad()
def predict_model(model, data, split, batch_size=1024, limit=None):
    model.eval()
    n = len(data.rows[split]) if limit is None else min(limit, len(data.rows[split]))
    scores = []
    for i in range(0, n, batch_size):
        batch = data.batch(split, np.arange(i, min(i + batch_size, n)), history=model.mode == 'history')
        scores.append(model(batch, data.catalog).sigmoid().numpy())
    return np.concatenate(scores)

def validate_submission(frame, expected_ids):
    if list(frame.columns) != ['row_id', 'click_probability']:
        raise ValueError('Expected row_id,click_probability')
    if not frame.row_id.is_unique or len(frame) != len(expected_ids):
        raise ValueError('Wrong row count or duplicate IDs')
    if not np.array_equal(frame.row_id.to_numpy(), np.asarray(expected_ids)):
        raise ValueError('row_id order mismatch')
    values = frame.click_probability.to_numpy()
    if not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
        raise ValueError('Invalid probabilities')

def predict(cache, checkpoint, split, output, data_dir, threads=4, batch_size=1024):
    started = time.monotonic()
    validate_cache_data(cache, data_dir)
    torch.set_num_threads(threads)
    bundle = torch.load(checkpoint, map_location='cpu', weights_only=False)
    data = Dataset(cache)
    for key in ['median', 'mean', 'std', 'knots']:
        np.testing.assert_array_equal(data.prep[key], bundle['base_bundle']['preprocessing'][key], err_msg='Incompatible checkpoint/cache: ' + key)
    if data.prep['vocab'] != bundle['base_bundle']['preprocessing']['vocab']:
        raise ValueError('Incompatible vocabulary')
    for key in ['median', 'mean', 'std']:
        np.testing.assert_array_equal(data.item_prep[key], bundle['item_preprocessing'][key])
    data.set_base(bundle['base_bundle'], splits=[split])
    coverage = None
    if bundle.get('collaborative'):
        from .collaborative import attach_collaborative
        coverage = attach_collaborative(data, bundle['collaborative'], [split])[split]
    model = load_ranker(bundle)
    scores = predict_model(model, data, split, batch_size)
    frame = pd.DataFrame({'row_id': data.rows[split].row_id, 'click_probability': scores})
    if split == 'test':
        sample = pd.read_csv(Path(data_dir) / 'sample_submission.csv')
        if set(frame.row_id) != set(sample.row_id) or not sample.row_id.is_unique:
            raise ValueError('Test IDs differ from sample_submission')
        frame = frame.set_index('row_id').loc[sample.row_id].reset_index()
        validate_submission(frame, sample.row_id)
    else:
        validate_submission(frame, data.rows[split].row_id)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    result = dict(split=split, rows=len(frame), checkpoint_sha256=sha256(checkpoint), seconds=round(time.monotonic() - started, 2), probability_min=float(scores.min()), probability_max=float(scores.max()), batch_size=batch_size, threads=threads, cache_manifest_sha256=sha256(Path(cache) / 'manifest.json'))
    if coverage is not None:
        result['collaborative_coverage'] = coverage
    write_json(output.with_suffix('.json'), result)
    return result

def evaluate(predictions, labels_path, output):
    pred = pd.read_csv(predictions)
    raw = pd.read_parquet(labels_path, columns=['row_id', 'clicked'])
    if not raw.row_id.is_unique or set(pred.row_id) != set(raw.row_id):
        raise ValueError('Labels and predictions IDs differ')
    validate_submission(pred, pred.row_id)
    aligned = pred.set_index('row_id').loc[raw.row_id].click_probability.to_numpy()
    result = dict(rows=len(raw), roc_auc=float(roc_auc_score(raw.clicked, aligned)), logloss=float(log_loss(raw.clicked, aligned)), ctr=float(raw.clicked.mean()), prediction_mean=float(aligned.mean()), evaluation='official development validation, repeatedly used')
    write_json(output, result)
    return result
