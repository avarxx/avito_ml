"""Listing and supplied pre-training history features, computed per row."""
import numpy as np
import pandas as pd
from ..schema import CATS as CAT_COLS
BOOL_COLS = ['delivery_available', 'seller_is_pro', 'has_image']

def history_features(df):
    """Aggregate the per-user view history against the candidate listing."""
    idx = df.index
    flat = df[['history']].explode('history')
    flat = flat[flat['history'].notna()]
    ev = pd.json_normalize(flat['history'])
    if len(ev) == 0:
        ev = pd.DataFrame(columns=['category', 'subcategory', 'brand', 'price', 'item_id', 'image_count', 'recency_rank', 'hours_before_training', 'delivery_available', 'seller_reviews'])
    for column in ['price', 'image_count', 'recency_rank', 'hours_before_training', 'delivery_available', 'seller_reviews']:
        ev[column] = pd.to_numeric(ev[column], errors='coerce')
    ev.index = flat.index
    flat = pd.concat([flat.drop(columns='history'), ev], axis=1)
    left = df[['category', 'subcategory', 'brand', 'price', 'item_id', 'image_count']]
    m = flat.join(left, rsuffix='_cand')
    out = pd.DataFrame(index=idx, dtype='float32')
    g = m.groupby(level=0)
    n = g.size().reindex(idx).fillna(0)
    for k in ['category', 'subcategory', 'brand']:
        match = (m[k] == m[f'{k}_cand']).fillna(False)
        cnt = match.groupby(level=0).sum().reindex(idx).fillna(0)
        out[f'h_match_{k}'] = cnt
        out[f'h_frac_{k}'] = cnt / n.replace(0, np.nan)
        if k == 'category':
            out['h_cat_best_recency'] = m[match].groupby(level=0)['recency_rank'].min().reindex(idx)
    same = (m['item_id'] == m['item_id_cand']).fillna(False)
    out['h_same_item'] = same.groupby(level=0).max().reindex(idx).fillna(0).astype('float32')
    out['h_same_item_recency'] = m[same].groupby(level=0)['recency_rank'].min().reindex(idx)
    out['h_price_mean'] = g['price'].mean().reindex(idx)
    out['h_price_std'] = g['price'].std().reindex(idx)
    out['h_price_min'] = g['price'].min().reindex(idx)
    out['h_price_max'] = g['price'].max().reindex(idx)
    ratio = df['price'] / (out['h_price_mean'] + 1.0)
    out['h_price_ratio'] = np.log1p(ratio.clip(upper=1000000.0)).astype('float32')
    out['h_hours_min'] = g['hours_before_training'].min().reindex(idx)
    out['h_hours_mean'] = g['hours_before_training'].mean().reindex(idx)
    out['h_recency_min'] = g['recency_rank'].min().reindex(idx)
    out['h_n_categories'] = g['category'].nunique().reindex(idx)
    out['h_n_brands'] = g['brand'].nunique().reindex(idx)
    out['h_img_mean'] = g['image_count'].mean().reindex(idx)
    out['h_delivery_frac'] = g['delivery_available'].mean().reindex(idx)
    out['h_reviews_mean'] = g['seller_reviews'].mean().reindex(idx)
    out['h_is_empty'] = (n == 0).astype('float32')
    return out.astype('float32')

def prepare(df, groups):
    out = pd.DataFrame(index=df.index)
    out['price_log'] = np.log1p(df['price'].clip(lower=0)).astype('float32')
    out['image_count'] = df['image_count'].astype('float32')
    out['seller_rating'] = df['seller_rating'].astype('float32')
    out['seller_reviews_log'] = np.log1p(df['seller_reviews'].fillna(0)).astype('float32')
    out['history_count'] = df['history_count'].astype('float32')
    for c in BOOL_COLS:
        out[c] = df[c].astype('float32')
    out['day_index'] = df['day_index'].astype('float32')
    out['hour'] = df['hour'].astype('float32')
    out['minute'] = df['minute'].astype('float32')
    out['time_of_day'] = (df['hour'] + df['minute'] / 60.0).astype('float32')
    for c in CAT_COLS:
        out[c] = df[c].fillna('__NA__')
    if 'B' in groups:
        out = out.join(history_features(df))
    return out
