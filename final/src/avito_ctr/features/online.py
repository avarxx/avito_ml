"""Label-free exposure counts; ties in minute are excluded."""
import numpy as np
import pandas as pd
CAUSAL = ['c_n_prev', 'c_price_mean_prev', 'c_price_max_prev', 'c_tod_since_first', 'c_item_seen_before']

def strict_context(d):
    t = d.day_index.astype('int64') * 1440 + d.hour.astype('int64') * 60 + d.minute.astype('int64')
    x = d[['session_id', 'item_id', 'price']].assign(time=t)
    b = x.groupby(['session_id', 'time']).price.agg(n='size', ps='sum', pm='max').sort_index()
    g = b.groupby(level=0, sort=False)
    b['c_n_prev'] = g.n.cumsum() - b.n
    b['c_price_mean_prev'] = (g.ps.cumsum() - b.ps) / b.c_n_prev.replace(0, np.nan)
    b['_mx'] = g.pm.cummax()
    b['c_price_max_prev'] = b.groupby(level=0)._mx.shift()
    keys = pd.MultiIndex.from_frame(x[['session_id', 'time']])
    f = b[CAUSAL[:3]].reindex(keys)
    f.index = d.index
    f['c_tod_since_first'] = t - x.groupby('session_id').time.transform('min')
    f['c_item_seen_before'] = (x.groupby(['session_id', 'item_id']).time.transform('min') < t).astype('float32')
    return f.astype('float32')

def _minutes(df):
    return df.day_index.to_numpy(dtype='int64') * 1440 + df.hour.to_numpy(dtype='int64') * 60 + df.minute.to_numpy(dtype='int64')

def _counts_for_group(data, group_cols, prefix, windows=(), with_price=False):
    """Bucket by group and minute; global prefix sums + bounded searches, O(n log n)."""
    key = pd.MultiIndex.from_frame(data[list(group_cols)].fillna('__MISSING__'))
    group, _ = pd.factorize(key, sort=False)
    tmp = pd.DataFrame({'g': group, 't': data['_time'].to_numpy()})
    if with_price:
        tmp['price'] = data.price.to_numpy(dtype='float64')
        tmp['request'] = data.request_id.to_numpy()
        bucket = tmp.groupby(['g', 't'], sort=True).agg(n=('g', 'size'), ps=('price', 'sum'), nr=('request', 'nunique'))
    else:
        bucket = tmp.groupby(['g', 't'], sort=True).size().to_frame('n')
    g = bucket.index.get_level_values(0).to_numpy(dtype='int64')
    t = bucket.index.get_level_values(1).to_numpy(dtype='int64')
    i = np.arange(len(bucket))
    new_group = np.r_[True, g[1:] != g[:-1]]
    first = np.maximum.accumulate(np.where(new_group, i, 0))
    stride = int(data['_time'].max() - data['_time'].min() + max([0, *windows]) + 3)
    composite = g * stride + t - int(data['_time'].min())
    p = np.r_[0.0, bucket.n.to_numpy(dtype='float64').cumsum()]
    bucket[f'{prefix}_n_prev'] = p[i] - p[first]
    for window in windows:
        left = np.searchsorted(composite, composite - window, side='left')
        left = np.maximum(left, first)
        bucket[f'{prefix}_n_{window // 60}h'] = p[i] - p[left]
    gap = np.where(new_group, np.nan, t - np.r_[0, t[:-1]])
    bucket[f'{prefix}_gap_minutes'] = gap
    if with_price:
        pp = np.r_[0.0, bucket.ps.to_numpy(dtype='float64').cumsum()]
        pr = np.r_[0.0, bucket.nr.to_numpy(dtype='float64').cumsum()]
        n = bucket[f'{prefix}_n_prev'].to_numpy()
        bucket[f'{prefix}_price_mean_prev'] = np.divide(pp[i] - pp[first], n, out=np.full(len(n), np.nan), where=n > 0)
        bucket[f'{prefix}_requests_prev'] = pr[i] - pr[first]
    columns = [c for c in bucket if c.startswith(prefix)]
    keys = pd.MultiIndex.from_arrays([group, data['_time'].to_numpy()])
    result = bucket[columns].reindex(keys).reset_index(drop=True).astype('float32')
    return result

def build_online_features(train_raw, valid_raw):
    """Previous observed impressions include earlier validation impressions, no labels.

    This models a chronological replay with train history retained. It does not
    claim that every real-world impression is represented in the supplied dataset.
    """
    cols = ['user_id', 'request_id', 'item_id', 'category', 'brand', 'price', 'day_index', 'hour', 'minute']
    data = pd.concat([train_raw[cols], valid_raw[cols]], ignore_index=True)
    data['_time'] = _minutes(data)
    user = _counts_for_group(data, ['user_id'], 'uo_user', [60, 360, 1440], True)
    user['uo_user_price_ratio_prev'] = np.log1p(data.price.to_numpy(dtype='float64') / (user.uo_user_price_mean_prev + 1)).astype('float32')
    blocks = [user]
    for column, prefix in [('item_id', 'uo_user_item'), ('category', 'uo_user_category'), ('brand', 'uo_user_brand')]:
        f = _counts_for_group(data, ['user_id', column], prefix)
        if column == 'item_id':
            f[f'{prefix}_first_seen'] = (f[f'{prefix}_n_prev'] == 0).astype('float32')
        else:
            f[f'{prefix}_frac_prev'] = np.divide(f[f'{prefix}_n_prev'], user.uo_user_n_prev, out=np.full(len(data), np.nan, dtype='float32'), where=user.uo_user_n_prev > 0)
        blocks.append(f)
    blocks.append(_counts_for_group(data, ['item_id'], 'uo_item', [60, 1440]))
    result = pd.concat(blocks, axis=1).astype('float32')
    a = result.iloc[:len(train_raw)].copy()
    b = result.iloc[len(train_raw):].copy()
    a.index, b.index = (train_raw.index, valid_raw.index)
    return (a, b)
