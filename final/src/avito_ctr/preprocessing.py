"""All distribution-dependent preprocessing is fitted on training rows only."""
import numpy as np
import pandas as pd
from .schema import CATS, NUMS

def transform(frame, prep):
    raw = frame[prep['numeric_columns']].to_numpy('float32')
    missing = np.isnan(raw)
    numeric = np.clip((np.where(missing, prep['median'], raw) - prep['mean']) / prep['std'], -8, 8).astype('float32')
    categorical = np.stack([frame[c].astype(str).map(prep['vocab'][c]).fillna(1).to_numpy('int64') for c in CATS], 1)
    if not np.isfinite(numeric).all():
        raise ValueError('Non-finite transformed features')
    return dict(numeric=numeric, missing=missing, categorical=categorical)

def fit_preprocessing(frame):
    columns = [c for c in frame if c not in CATS]
    x = frame[columns].astype('float32')
    vocab = {c: {v: i + 2 for i, v in enumerate(sorted(frame[c].astype(str).unique()))} for c in CATS}
    prep = dict(numeric_columns=columns, category_columns=CATS, vocab=vocab, raw_cardinalities=[len(vocab[c]) for c in CATS], median=x.median().to_numpy(), mean=x.mean().to_numpy(), std=x.std(ddof=0).replace(0, 1.0).to_numpy(), normalized=False)
    prep['knots'] = np.quantile(transform(frame, prep)['numeric'], np.linspace(0, 1, 17), axis=0).T.astype('float32')
    return prep

def numerical(frame):
    a = np.stack([pd.to_numeric(frame[c], errors='coerce').to_numpy('float32') for c in NUMS], 1)
    for j in [0, 1, 3]:
        a[:, j] = np.log1p(np.maximum(a[:, j], 0))
    return a

def fit_items(frame, prep):
    a = numerical(frame)
    std = np.nanstd(a, axis=0)
    std[std == 0] = 1
    return dict(mean=np.nanmean(a, axis=0), std=std, median=np.nanmedian(a, axis=0), fields=NUMS, vocab=prep['vocab'], cards=prep['raw_cardinalities'])

def convert_items(frame, prep, catalog_ids):
    ix = catalog_ids.get_indexer(frame.item_id)
    ix[ix < 0] = len(catalog_ids)
    a = numerical(frame)
    missing = np.isnan(a)
    a = np.clip((np.where(missing, prep['median'], a) - prep['mean']) / prep['std'], -8, 8).astype('float32')
    if not np.isfinite(a).all():
        raise ValueError('Non-finite item features')
    cat = np.stack([frame[c].fillna('__NA__').astype(str).map(prep['vocab'][c]).fillna(1).to_numpy('int16') for c in CATS], 1)
    return dict(item=ix.astype('int32'), cat=cat, num=a, miss=missing, img=frame.has_image.fillna(False).to_numpy(bool))
