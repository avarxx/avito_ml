"""Memory-mapped tensors and ragged full history batches."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .history import expand
from .models import AttributePLE

class Dataset:

    def __init__(self, cache):
        self.root = Path(cache)
        self.prep = torch.load(self.root / 'preprocessing.pt', map_location='cpu', weights_only=False)
        self.item_prep = torch.load(self.root / 'item_preprocessing.pt', map_location='cpu', weights_only=False)
        self.rows = {s: pd.read_parquet(self.root / f'{s}_rows.parquet') for s in ['train', 'val', 'test']}
        self.arrays = {s: {k: np.load(self.root / f'{s}_{k}.npy', mmap_mode='c') for k in ['numeric', 'missing', 'categorical']} for s in self.rows}
        source = pd.read_parquet(self.root / 'source_rows.parquet')
        idx = pd.Index(source.row_id)
        self.global_rows = {s: idx.get_indexer(self.rows[s].row_id) for s in self.rows}
        self.pool = {k: np.load(self.root / f'candidate_{k}.npy', mmap_mode='r') for k in ['item', 'cat', 'num', 'miss', 'img']}
        self.hist = {k: np.load(self.root / f'history_{k}.npy', mmap_mode='r') for k in self.pool}
        self.offsets = np.load(self.root / 'history_offsets.npy', mmap_mode='r')
        self.hours = np.load(self.root / 'history_hours.npy', mmap_mode='r')
        self.rank = np.load(self.root / 'history_rank.npy', mmap_mode='r')
        self.start, self.stop, self.order, self.minute = [np.load(self.root / f'{k}.npy', mmap_mode='r') for k in ['start', 'stop', 'order', 'minute']]
        self.user = pd.factorize(source.user_id)[0]
        self.session = pd.factorize(source.session_id)[0]
        self.catalog = {p.stem: torch.from_numpy(np.load(p, mmap_mode='c')) for p in (self.root / 'catalog').glob('*.npy')}
        self.lengths = {s: np.diff(self.offsets)[g] + self.stop[g] - self.start[g] for s, g in self.global_rows.items()}
        self.base = {}
        self.collaborative = {}

    def tabular_batch(self, split, indices):
        return {k: torch.from_numpy(a[indices]) for k, a in self.arrays[split].items()}

    def set_base(self, bundle, splits=('train', 'val', 'test')):
        model = AttributePLE(bundle['preprocessing'])
        model.load_state_dict(bundle['state_dict'])
        model.eval()
        model.requires_grad_(False)
        capture = {}
        hook = model.tabular.register_forward_hook(lambda m, i, o: capture.update(tab=o))
        with torch.no_grad():
            for s in splits:
                n = len(self.rows[s])
                tab = torch.empty(n, 64)
                logit = torch.empty(n)
                for i in range(0, n, 4096):
                    z = model(self.tabular_batch(s, slice(i, i + 4096)))
                    tab[i:i + 4096] = capture['tab']
                    logit[i:i + 4096] = z
                self.base[s] = dict(tab=tab, logit=logit)
        hook.remove()

    def batch(self, split, indices, history=False):
        indices = np.asarray(indices)
        g = self.global_rows[split][indices]
        n = len(indices)
        out = {k: self.base[split][k][indices] for k in ['tab', 'logit']}
        if split in self.collaborative:
            out['collaborative'] = self.collaborative[split][indices]
        out['candidate'] = {k: torch.from_numpy(a[g]) for k, a in self.pool.items()}
        out['stats'] = torch.zeros(n, 9)
        if not history:
            return out
        hi, ho = expand(self.offsets[g], self.offsets[g + 1])
        past, po = expand(self.start[g], self.stop[g])
        pi = self.order[past]
        assert np.all(self.minute[pi] < self.minute[g[po]]) and np.all(self.user[pi] == self.user[g[po]])
        owner = np.r_[ho, po]
        source = np.r_[np.zeros(len(ho), dtype='int64'), np.where(self.session[pi] == self.session[g[po]], 1, 2)]
        event = {k: np.concatenate([self.hist[k][hi], self.pool[k][pi]]) for k in self.pool}
        age = np.r_[self.hours[hi] + self.minute[g[ho]] / 60.0, (self.minute[g[po]] - self.minute[pi]) / 60.0]
        assert np.all(age >= 0)
        meta = np.stack([np.log1p(age), np.r_[1 / np.maximum(self.rank[hi], 1), np.zeros(len(po))]], axis=1).astype('float32')
        count = np.zeros((n, 3), dtype='float32')
        rep = np.zeros_like(count)
        np.add.at(count, (owner, source), 1)
        np.add.at(rep, (owner, source), (event['item'] == self.pool['item'][g[owner]]).astype('float32'))
        np.testing.assert_array_equal(count.sum(1), self.lengths[split][indices])
        out.update(event={k: torch.from_numpy(v) for k, v in event.items()}, owner=torch.from_numpy(owner), source=torch.from_numpy(source), metadata=torch.from_numpy(meta), stats=torch.from_numpy(np.concatenate([np.log1p(count), count == 0, np.log1p(rep)], axis=1).astype('float32')))
        return out
