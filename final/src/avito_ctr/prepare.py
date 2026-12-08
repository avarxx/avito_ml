"""Build all features directly from raw Parquet; no research-cache dependency."""
import gc
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from .schema import CATS, NUMS
from .features.listing import prepare as listing_features
from .features.online import strict_context, build_online_features, _minutes
from .features.request import request_features
from .features.target import build_features as target_features
from .preprocessing import fit_preprocessing, fit_items, transform, convert_items
from .history import make_index
from .utils import sha256, write_json, source_digest

def read_raw(path, labels=False):
    cols = [c for c in pq.read_schema(path).names if c != 'history' and (labels or c != 'clicked')]
    return pd.read_parquet(path, columns=cols)

def history_age(frame):
    lengths = np.array([0 if h is None else len(h) for h in frame.history], dtype='int64')
    rows = np.repeat(np.arange(len(frame)), lengths)
    age = np.array([e['hours_before_training'] for h in frame.history if h is not None for e in h], dtype='float32')
    age += (_minutes(frame).astype('float64') / 60.0).astype('float32')[rows]
    minimum = np.full(len(frame), np.inf, dtype='float32')
    np.minimum.at(minimum, rows, age)
    minimum[lengths == 0] = np.nan
    mean = np.divide(np.bincount(rows, weights=age, minlength=len(frame)), lengths, out=np.full(len(frame), np.nan), where=lengths > 0)
    return pd.DataFrame({'raw_history_age_min': minimum, 'raw_history_age_mean': mean}, index=frame.index).astype('float32')

def listing_from_parquet(path, batch_size=16384):
    parts = []
    cols = [*CATS, *NUMS, 'has_image', 'history_count', 'day_index', 'hour', 'minute', 'item_id', 'history']
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=cols):
        frame = batch.to_pandas()
        parts.append(pd.concat([listing_features(frame, 'AB'), history_age(frame)], axis=1))
    return pd.concat(parts, ignore_index=True)

def build_catalog(data_dir, output):
    output.mkdir(parents=True, exist_ok=True)
    source = data_dir / 'item_embeddings.parquet'
    ids = pq.read_table(source, columns=['item_id']).to_pandas()
    if not ids.item_id.is_unique:
        raise ValueError('Duplicate catalog item_id')
    ids.to_parquet(output / 'ids.parquet', index=False)
    for name, dim in [('text', 384), ('image', 512)]:
        a = pq.read_table(source, columns=[name + '_embedding'])[0].combine_chunks().values.to_numpy().reshape(-1, dim).astype('float32')
        norm = np.linalg.norm(a, axis=1)
        ok = np.isfinite(a).all(1) & np.isfinite(norm) & (norm > 1e-06)
        a[~ok] = 0
        norm[~ok] = 0
        a /= np.maximum(norm[:, None], 1e-06)
        for key, value in [(name, a), (name + '_valid', ok), (name + '_norm', np.log1p(norm))]:
            value = np.concatenate([value, np.zeros((1, *value.shape[1:]), dtype=value.dtype)])
            np.save(output / f'{key}.npy', value, allow_pickle=False)
    return pd.Index(ids.item_id)

def prepare(data_dir, cache, checkpoint=None):
    data_dir, cache = map(Path, (data_dir, cache))
    checkpoint = Path(checkpoint) if checkpoint else None
    inputs = {p.name: sha256(p) for p in [*(data_dir / f'{s}.parquet' for s in ['train', 'val', 'test']), data_dir / 'item_embeddings.parquet']}
    expected = dict(inputs=inputs, checkpoint_sha256=sha256(checkpoint) if checkpoint else None, code={k: v for k, v in source_digest().items() if k.startswith('features/') or k in ['prepare.py', 'preprocessing.py', 'schema.py', 'history.py', 'utils.py']})
    manifest_path = cache / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['identity'] != expected:
            raise ValueError('Stale cache: use a new --cache directory')
        print('Verified existing cache identity', flush=True)
        return manifest
    if cache.exists() and any(cache.iterdir()):
        raise FileExistsError('Incomplete cache: choose a new --cache directory')
    cache.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    splits = ['train', 'val', 'test']
    raw = {s: read_raw(data_dir / f'{s}.parquet', labels=s == 'train') for s in splits}
    for i, s in enumerate(splits):
        if not raw[s].row_id.is_unique:
            raise ValueError('Duplicate row_id')
        if raw[s].assign(t=_minutes(raw[s])).groupby('request_id').t.nunique().max() != 1:
            raise ValueError('Request spans multiple minutes')
        for prior in splits[:i]:
            for col in ['row_id', 'request_id', 'session_id']:
                if not set(raw[prior][col]).isdisjoint(raw[s][col]):
                    raise ValueError(f'Split overlap: {col}')
            if _minutes(raw[prior]).max() >= _minutes(raw[s]).min():
                raise ValueError('Non-temporal split')
    other = pd.concat([raw['val'], raw['test']], ignore_index=True)
    print('Building label-free exposure counts', flush=True)
    ot, ov = build_online_features(raw['train'], other)
    print('Building session-fold OOF priors from train labels only', flush=True)
    tt, tv = target_features(raw['train'], other)
    columns = json.loads((Path(__file__).parent / 'features/columns.json').read_text())
    bundle = torch.load(checkpoint, map_location='cpu', weights_only=False) if checkpoint else None
    reference = bundle['base_bundle']['preprocessing'] if bundle else None
    iprep = bundle['item_preprocessing'] if bundle else None
    fitted = None
    for s in splits:
        print('Building listing/history features:', s, flush=True)
        n = len(raw[s])
        start = 0 if s != 'test' else len(raw['val'])
        online = ot if s == 'train' else ov.iloc[start:start + n].reset_index(drop=True)
        target = tt if s == 'train' else tv.iloc[start:start + n].reset_index(drop=True)
        frame = pd.concat([listing_from_parquet(data_dir / f'{s}.parquet'), strict_context(raw[s]), request_features(raw[s]), online, target], axis=1)[columns]
        if len(frame) != n or not frame.columns.is_unique:
            raise ValueError('Feature alignment')
        if s == 'train':
            fitted = fit_preprocessing(frame)
            if reference is None:
                reference = fitted
            if fitted['vocab'] != reference['vocab']:
                raise ValueError('Category preprocessing mismatch')
            for k in ['median', 'mean', 'std', 'knots']:
                np.testing.assert_allclose(fitted[k], reference[k], rtol=3e-06, atol=3e-06, err_msg=k)
            actual_items = fit_items(raw[s], fitted)
            if iprep is None:
                iprep = actual_items
            for k in ['median', 'mean', 'std']:
                np.testing.assert_array_equal(actual_items[k], iprep[k])
        frame.to_parquet(cache / f'{s}_features.parquet', index=False)
        for k, a in transform(frame, reference).items():
            np.save(cache / f'{s}_{k}.npy', a, allow_pickle=False)
        raw[s][['row_id', *(['clicked'] if s == 'train' else [])]].to_parquet(cache / f'{s}_rows.parquet', index=False)
        del frame
        gc.collect()
    torch.save(reference, cache / 'preprocessing.pt')
    torch.save(iprep, cache / 'item_preprocessing.pt')
    del ot, ov, tt, tv, other
    gc.collect()
    print('Preparing content catalog and full-history index', flush=True)
    ids = build_catalog(data_dir, cache / 'catalog')
    rows = pd.concat([raw[s] for s in splits], ignore_index=True)
    minute = _minutes(rows)
    order, start, stop = make_index(rows.user_id.to_numpy(), minute, rows.row_id.to_numpy())
    for k, a in [('minute', minute), ('order', order), ('start', start), ('stop', stop)]:
        np.save(cache / f'{k}.npy', a, allow_pickle=False)
    for k, a in convert_items(rows, iprep, ids).items():
        np.save(cache / f'candidate_{k}.npy', a, allow_pickle=False)
    rows[['row_id', 'user_id', 'session_id', 'request_id']].to_parquet(cache / 'source_rows.parquet', index=False)
    offsets = [np.array([0], dtype='int64')]
    hs = []
    rs = []
    parts = {k: [] for k in ['item', 'cat', 'num', 'miss', 'img']}
    total = 0
    for s in splits:
        column = pq.read_table(data_dir / f'{s}.parquet', columns=['history'])[0].combine_chunks()
        flat = column.flatten()
        off = column.offsets.to_numpy().astype('int64')
        fields = ['item_id', 'has_image', *CATS, *NUMS]
        frame = pd.DataFrame({c: flat.field(c).to_pandas() for c in fields})
        for k, a in convert_items(frame, iprep, ids).items():
            parts[k].append(a)
        offsets.append(off[1:] + total)
        total += len(flat)
        hours = flat.field('hours_before_training').to_numpy().astype('float32')
        if not (np.isfinite(hours).all() and (hours >= 0).all()):
            raise ValueError('Invalid supplied history age')
        hs.append(hours)
        rs.append(flat.field('recency_rank').to_numpy().astype('float32'))
        del column, flat, frame
        gc.collect()
    for k, arrays in parts.items():
        np.save(cache / f'history_{k}.npy', np.concatenate(arrays), allow_pickle=False)
    for k, arrays in [('offsets', offsets), ('hours', hs), ('rank', rs)]:
        np.save(cache / f'history_{k}.npy', np.concatenate(arrays), allow_pickle=False)
    manifest = dict(identity=expected, rows={s: len(raw[s]) for s in splits}, features=len(columns), supplied_history_events=total, seconds=round(time.monotonic() - started, 2), validation_labels_read=False, test_labels_read=False, preprocessing_refitted_on_train=True, checked_against_checkpoint=checkpoint is not None, history_policy='same device, strictly earlier minute, all sessions, no cap')
    write_json(manifest_path, manifest)
    print(json.dumps(manifest['rows']), flush=True)
    return manifest
