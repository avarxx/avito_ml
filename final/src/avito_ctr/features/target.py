"""Session-fold OOF priors. Evaluation labels are never read.

OOF is grouped by session, not chronological within training.
"""
import numpy as np
import pandas as pd
REQUIRED_COLUMNS = ['session_id', 'item_id', 'user_id', 'brand', 'subcategory', 'category', 'price', 'condition', 'condition_clothing', 'condition_furniture', 'materials']
CONTENT_KEYS = ['brand', 'subcategory', 'brand_subcategory', 'subcategory_condition', 'subcategory_materials', 'subcategory_price_bucket']
FEATURE_GROUPS = {'item_session_oof': ['bt_item_oof_k10', 'bt_item_oof_k40', 'bt_item_oof_k200', 'bt_item_oof_log_count', 'bt_item_oof_unseen'], 'item_leave_session_out': ['bt_item_lso_k40', 'bt_item_lso_k200', 'bt_item_lso_log_count'], 'content_session_oof': [name for key in CONTENT_KEYS for name in [f'bt_{key}_oof_k100', f'bt_{key}_oof_log_count']], 'user_session_oof': ['bt_user_oof_k40', 'bt_user_oof_k200', 'bt_user_oof_log_count', 'bt_user_oof_unseen'], 'price_relative': ['bt_log_price_vs_brand', 'bt_log_price_vs_subcategory', 'bt_log_price_vs_brand_subcategory', 'bt_log_price_subcategory_robust_z']}
KEY_COLUMNS = {'item': ['item_id'], 'user': ['user_id'], 'brand': ['brand'], 'subcategory': ['subcategory'], 'brand_subcategory': ['brand', 'subcategory'], 'subcategory_condition': ['subcategory', '_condition'], 'subcategory_materials': ['subcategory', 'materials'], 'subcategory_price_bucket': ['subcategory', '_price_bucket']}

def _prepared(raw: pd.DataFrame) -> pd.DataFrame:
    missing = set(REQUIRED_COLUMNS) - set(raw)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')
    if not raw.index.is_unique:
        raise ValueError('Each input frame must have a unique index')
    d = raw[REQUIRED_COLUMNS].copy()
    condition = pd.Series('__MISSING__', index=raw.index, dtype='object')
    for col in ['condition', 'condition_furniture', 'condition_clothing']:
        present = d[col].notna()
        condition.loc[present] = col + '=' + d.loc[present, col].astype(str)
    d['_condition'] = condition
    p = pd.to_numeric(d.price, errors='coerce').clip(lower=0).astype('float64')
    d['_price_bucket'] = np.floor(np.log2(p + 1)).fillna(-1).astype('int16')
    d['_log_price'] = np.log1p(p)
    return d

def _codes(tr: pd.DataFrame, va: pd.DataFrame, cols: list[str]):
    """Factorized lookup keys; the integer codes are never emitted as features."""
    full = pd.concat([tr[cols], va[cols]], ignore_index=True)
    for c in cols:
        full[c] = full[c].astype('string').fillna('\x00MISSING')
    index = pd.MultiIndex.from_frame(full)
    code, values = pd.factorize(index, sort=False)
    return (code[:len(tr)], code[len(tr):], len(values))

def _session_folds(tr: pd.DataFrame, n_folds: int):
    return (pd.util.hash_pandas_object(tr.session_id, index=False).to_numpy(dtype='uint64') % n_folds).astype('int64')

def _prior_excluding_groups(y: np.ndarray, group: np.ndarray, n_groups: int):
    count = np.bincount(group, minlength=n_groups)
    total = np.bincount(group, weights=y, minlength=n_groups)
    n_other = len(y) - count
    prior = np.full(n_groups, 0.5, dtype='float64')
    np.divide(y.sum() - total, n_other, out=prior, where=n_other > 0)
    return prior

def _oof_stats(tr_code, va_code, n_keys, folds, n_folds, y):
    total_n = np.bincount(tr_code, minlength=n_keys)
    total_y = np.bincount(tr_code, weights=y, minlength=n_keys)
    fold_key = tr_code * n_folds + folds
    fold_n = np.bincount(fold_key, minlength=n_keys * n_folds)
    fold_y = np.bincount(fold_key, weights=y, minlength=n_keys * n_folds)
    return (total_y[tr_code] - fold_y[fold_key], total_n[tr_code] - fold_n[fold_key], total_y[va_code], total_n[va_code])

def _put_te(out_tr, out_va, prefix, stats, prior_tr, prior_va, smoothings, add_unseen=False):
    sum_tr, count_tr, sum_va, count_va = stats
    for k in smoothings:
        out_tr[f'{prefix}_k{k}'] = (sum_tr + k * prior_tr) / (count_tr + k)
        out_va[f'{prefix}_k{k}'] = (sum_va + k * prior_va) / (count_va + k)
    out_tr[f'{prefix}_log_count'] = np.log1p(count_tr)
    out_va[f'{prefix}_log_count'] = np.log1p(count_va)
    if add_unseen:
        out_tr[f'{prefix}_unseen'] = (count_tr == 0).astype('float64')
        out_va[f'{prefix}_unseen'] = (count_va == 0).astype('float64')

def build_features(train_raw: pd.DataFrame, valid_raw: pd.DataFrame, n_folds: int=5):
    """Return 28 float32 features with the original input indexes preserved.

    ``valid_raw.clicked`` is intentionally never inspected. Any outer train/valid
    split, including day 0 -> day 1, must invoke this function from its raw rows.
    Grouping the folds by user_id would erase user_id TE for every train row;
    session-grouped folds retain evidence from a user's other sessions instead.
    """
    if n_folds < 2:
        raise ValueError('n_folds must be >= 2')
    tr, va = (_prepared(train_raw), _prepared(valid_raw))
    y = train_raw['clicked'].to_numpy(dtype='float64')
    if len(y) == 0 or not np.isin(y, [0, 1]).all():
        raise ValueError('Training labels must be nonempty binary values')
    folds = _session_folds(tr, n_folds)
    prior_tr = _prior_excluding_groups(y, folds, n_folds)[folds]
    prior_va = float(y.mean())
    ot, ov = ({}, {})
    for name in ['item', *CONTENT_KEYS, 'user']:
        ct, cv, n_keys = _codes(tr, va, KEY_COLUMNS[name])
        stats = _oof_stats(ct, cv, n_keys, folds, n_folds, y)
        ks = [10, 40, 200] if name == 'item' else [40, 200] if name == 'user' else [100]
        _put_te(ot, ov, f'bt_{name}_oof', stats, prior_tr, prior_va, ks, add_unseen=name in ['item', 'user'])
        if name == 'item':
            pair = pd.MultiIndex.from_frame(tr[['session_id', 'item_id']])
            pair_code, pair_values = pd.factorize(pair, sort=False)
            pc = np.bincount(pair_code, minlength=len(pair_values))
            py = np.bincount(pair_code, weights=y, minlength=len(pair_values))
            tc = np.bincount(ct, minlength=n_keys)
            ty = np.bincount(ct, weights=y, minlength=n_keys)
            session_code, sessions = pd.factorize(tr.session_id, sort=False)
            session_prior = _prior_excluding_groups(y, session_code, len(sessions))[session_code]
            lso_stats = (ty[ct] - py[pair_code], tc[ct] - pc[pair_code], ty[cv], tc[cv])
            _put_te(ot, ov, 'bt_item_lso', lso_stats, session_prior, prior_va, [40, 200])
    global_median = float(tr._log_price.median())
    for name in ['brand', 'subcategory', 'brand_subcategory']:
        ct, cv, n_keys = _codes(tr, va, KEY_COLUMNS[name])
        reference = pd.DataFrame({'key': ct, 'price': tr._log_price.to_numpy()})
        med = reference.groupby('key', sort=False).price.median()
        med_array = np.full(n_keys, global_median)
        med_array[med.index.to_numpy()] = med.fillna(global_median)
        ot[f'bt_log_price_vs_{name}'] = tr._log_price.to_numpy() - med_array[ct]
        ov[f'bt_log_price_vs_{name}'] = va._log_price.to_numpy() - med_array[cv]
        if name == 'subcategory':
            quant = reference.groupby('key', sort=False).price.quantile([0.25, 0.75]).unstack()
            global_iqr = max(float(tr._log_price.quantile(0.75) - tr._log_price.quantile(0.25)), 0.05)
            iqr = np.full(n_keys, global_iqr)
            iqr[quant.index.to_numpy()] = (quant[0.75] - quant[0.25]).fillna(global_iqr).clip(lower=0.05)
            ot['bt_log_price_subcategory_robust_z'] = ot['bt_log_price_vs_subcategory'] / iqr[ct]
            ov['bt_log_price_subcategory_robust_z'] = ov['bt_log_price_vs_subcategory'] / iqr[cv]
    ordered = [c for cols in FEATURE_GROUPS.values() for c in cols]
    xt = pd.DataFrame(ot, index=train_raw.index)[ordered].astype('float32')
    xv = pd.DataFrame(ov, index=valid_raw.index)[ordered].astype('float32')
    return (xt, xv)

def _self_test():
    n = 24
    d = pd.DataFrame({'session_id': [f's{i // 2}' for i in range(n)], 'item_id': [f'i{i % 5}' for i in range(n)], 'user_id': [f'u{i // 2 % 4}' for i in range(n)], 'brand': [f'b{i % 3}' for i in range(n)], 'subcategory': [f'sc{i % 2}' for i in range(n)], 'category': ['bags'] * n, 'price': np.arange(n) * 100 + 50, 'condition': ['used'] * n, 'condition_clothing': [None] * n, 'condition_furniture': [None] * n, 'materials': ['leather'] * n, 'clicked': np.arange(n) % 3 == 0}, index=np.arange(n) * 7 + 100)
    v = d.iloc[:5].copy()
    v.index = np.arange(5) * 3 + 900
    v.loc[v.index[0], 'item_id'] = 'unseen'
    a, b = build_features(d, v)
    assert a.shape == (24, 28) and b.shape == (5, 28)
    assert np.isfinite(a.to_numpy()).all() and np.isfinite(b.to_numpy()).all()
    _, b2 = build_features(d, v.assign(clicked=~v.clicked))
    pd.testing.assert_frame_equal(b, b2)
    a2, b2 = build_features(d.sample(frac=1, random_state=21), v)
    pd.testing.assert_frame_equal(a.sort_index(), a2.sort_index())
    pd.testing.assert_frame_equal(b, b2)
    changed = d.copy()
    mask = d.session_id == d.session_id.iloc[0]
    changed.loc[mask, 'clicked'] = ~changed.loc[mask, 'clicked']
    a3, _ = build_features(changed, v)
    pd.testing.assert_frame_equal(a.loc[mask], a3.loc[mask])
    assert b.iloc[0].bt_item_oof_unseen == 1
    assert abs(b.iloc[0].bt_item_oof_k40 - d.clicked.mean()) < 1e-07
    print('PASS: validation-label independence, permutation invariance, own-session-label exclusion, unknown fallback, shape and finiteness')
