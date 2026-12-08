"""iALS on train-device views before train; per-query history fold-in at inference.

No click labels or validation/test histories enter factor fitting. Item IDs are
saved with the factors so catalog row order is not part of the model contract.
"""
import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from .history import expand


def binary_matrix(rows, columns, shape, confidence):
    matrix = csr_matrix((np.ones(len(rows), dtype='float32'), (rows, columns)), shape=shape)
    matrix.sum_duplicates()
    matrix.data[:] = confidence
    matrix.sort_indices()
    return matrix


def history_events(data, split):
    g = data.global_rows[split]
    ix, owner = expand(data.offsets[g], data.offsets[g + 1])
    age = data.hours[ix]
    if not np.isfinite(age).all() or (age < 0).any():
        raise ValueError('Invalid supplied history age')
    # Hour zero is ambiguous. The last catalog row is unknown/padding.
    valid = (age > 0) & (data.hist['item'][ix] < len(data.catalog['text']) - 1)
    return data.hist['item'][ix[valid]], owner[valid], int((age == 0).sum())


def train_graph(data, confidence):
    items, owner, excluded = history_events(data, 'train')
    known_items = np.unique(items)
    if not len(known_items):
        raise ValueError('No strictly pretrain views for iALS')
    users, unique = pd.factorize(data.user[data.global_rows['train']], sort=False)
    graph = binary_matrix(users[owner], np.searchsorted(known_items, items),
                          (len(unique), len(known_items)), confidence)
    audit = dict(devices=len(unique), items=len(known_items), unique_pairs=graph.nnz,
                 hour_zero_excluded=excluded, fit_split='train', labels_used=False,
                 event_policy='supplied views with hours_before_training > 0',
                 duplicate_policy='one binary device-item edge')
    return graph, known_items, audit


class CollaborativeFeatures:
    def __init__(self, bundle, catalog_ids):
        from implicit.cpu.als import AlternatingLeastSquares
        self.bundle = bundle
        self.als = AlternatingLeastSquares(factors=bundle['config']['factors'],
            regularization=bundle['config']['regularization'], alpha=1., num_threads=4)
        self.als.item_factors = np.asarray(bundle['item_factors'], dtype='float32')
        self.als.user_factors = np.zeros((1, self.als.item_factors.shape[1]), dtype='float32')
        # The content catalog appends its unknown/padding row at the end.
        self.lookup = np.r_[pd.Index(bundle['item_ids']).get_indexer(catalog_ids), -1].astype('int32')

    @classmethod
    def fit(cls, data, config):
        from implicit.cpu.als import AlternatingLeastSquares
        graph, known, audit = train_graph(data, config['confidence'])
        als = AlternatingLeastSquares(factors=config['factors'], regularization=config['regularization'],
            iterations=config['iterations'], alpha=1., use_cg=True,
            num_threads=config.get('threads', 4), random_state=config['seed'])
        als.fit(graph, show_progress=False)
        ids = pd.read_parquet(data.root / 'catalog/ids.parquet').iloc[:, 0].to_numpy()
        bundle = dict(config=config, item_ids=ids[known], item_factors=als.item_factors,
                      fit_audit=audit, feature_count=3 * config['factors'] + 8)
        encoder = cls(bundle, ids)
        train, coverage = encoder.raw_features(data, 'train')
        mean = train.mean(0, dtype='float64').astype('float32')
        std = train.std(0, dtype='float64').astype('float32')
        std[std < 1e-6] = 1.
        bundle.update(mean=mean, std=std, normalization_fit_split='train')
        return encoder, encoder.normalize(train), coverage

    def raw_features(self, data, split):
        items, owner, _ = history_events(data, split)
        mapped = self.lookup[items]
        valid = mapped >= 0
        n = len(data.global_rows[split])
        query = binary_matrix(owner[valid], mapped[valid], (n, len(self.als.item_factors)),
                              self.bundle['config']['confidence'])
        g = data.global_rows[split]
        candidate = self.lookup[data.pool['item'][g]]
        known_candidate = candidate >= 0
        known_profile = np.diff(query.indptr) > 0
        total = data.offsets[g + 1] - data.offsets[g]
        features = np.empty((n, self.bundle['feature_count']), dtype='float32')
        for lo in range(0, n, 32768):
            hi = min(n, lo + 32768)
            q = query[lo:hi]
            u = self.als.recalculate_user(np.arange(lo, hi), q)
            v = np.zeros_like(u)
            ok = known_candidate[lo:hi]
            v[ok] = self.als.item_factors[candidate[lo:hi][ok]]
            un, vn = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
            dot = (u * v).sum(1)
            stats = np.stack([dot, dot / np.maximum(un * vn, 1e-8), un, vn, ok,
                              known_profile[lo:hi], np.log1p(np.diff(q.indptr)), np.log1p(total[lo:hi])], axis=1)
            features[lo:hi] = np.concatenate([u, v, u * v, stats], axis=1)
        if not np.isfinite(features).all():
            raise ValueError('Non-finite collaborative features')
        coverage = dict(rows=n, candidate_fraction=float(known_candidate.mean()),
                        profile_fraction=float(known_profile.mean()),
                        usable_fraction=float((known_candidate & known_profile).mean()))
        return features, coverage

    def normalize(self, values):
        # Chunked in-place transform keeps full-dataset memory bounded.
        for lo in range(0, len(values), 32768):
            values[lo:lo + 32768] = np.clip((values[lo:lo + 32768] - self.bundle['mean']) /
                                           self.bundle['std'], -8, 8)
        return values

    def transform(self, data, split):
        values, coverage = self.raw_features(data, split)
        return self.normalize(values), coverage


def attach_collaborative(data, bundle, splits):
    ids = pd.read_parquet(data.root / 'catalog/ids.parquet').iloc[:, 0].to_numpy()
    encoder = CollaborativeFeatures(bundle, ids)
    coverage = {}
    for split in splits:
        values, coverage[split] = encoder.transform(data, split)
        data.collaborative[split] = torch.from_numpy(values)
    return coverage
