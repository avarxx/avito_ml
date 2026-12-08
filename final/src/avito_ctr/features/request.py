"""Features of the complete current slate, assumed known before ranking."""
import numpy as np
import pandas as pd

def request_features(raw):
    d = raw[['request_id', 'item_id', 'price', 'category', 'brand']].copy()
    for c in ['category', 'brand']:
        d[c] = d[c].astype('string').fillna('__MISSING__')
    d['_price'] = d.price.astype('float64').clip(lower=0)
    d['_lp'] = np.log1p(d._price)
    request = d.groupby('request_id', sort=False, observed=True)
    n = request.item_id.transform('size')
    out = {'req_n': n, 'req_n_items': request.item_id.transform('nunique')}
    out['bq_n_categories'] = request.category.transform('nunique')
    out['bq_n_brands'] = request.brand.transform('nunique')
    out['bq_price_rank'] = request._price.rank(method='average') / n
    out['bq_price_log_mean'] = request._lp.transform('mean')
    out['bq_price_log_std'] = request._lp.transform('std')
    out['bq_price_vs_mean'] = d._lp - out['bq_price_log_mean']
    for field in ['brand', 'category']:
        out[f'bq_same_{field}_fraction'] = d.groupby(['request_id', field], sort=False, observed=True).item_id.transform('size') / n
    return pd.DataFrame(out, index=raw.index).astype('float32')
