"""Frozen PLE baseline and candidate-conditioned attention residual."""
import torch
from torch import nn
from torch.nn import functional as F
from .schema import CATS
MODES = ['capacity', 'candidate', 'history_stats', 'history']

def block(n, d, drop=0.1):
    return nn.Sequential(nn.Linear(n, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(drop))

class AttributePLE(nn.Module):
    """Numeric PLE plus categorical embeddings. Keep RNG draw order compatible with retained weights."""

    def __init__(self, prep):
        super().__init__()
        n = len(prep['numeric_columns'])
        cards = prep['raw_cardinalities']
        dims = [4 if c <= 4 else 8 if c <= 64 else 16 for c in cards]
        self.embeddings = nn.ModuleList([nn.Embedding(c + 2, d, padding_idx=0) for c, d in zip(cards, dims)])
        # Original initialization order is retained for seed-level reproduction.
        self.tabular = nn.Sequential(block(2 * n + sum(dims), 128), block(128, 64))
        self.head = nn.Linear(64, 1)
        self.register_buffer('knots', torch.as_tensor(prep['knots'], dtype=torch.float32))
        self.numeric_weight = nn.Parameter(torch.empty(n, self.knots.shape[1] - 1, 4))
        nn.init.normal_(self.numeric_weight, std=0.03)
        self.tabular = nn.Sequential(block(6 * n + sum(dims), 128), block(128, 64))

    def forward(self, batch):
        numeric, missing, categorical = [batch[k] for k in ['numeric', 'missing', 'categorical']]
        width = self.knots[:, 1:] - self.knots[:, :-1]
        encoded = ((numeric[:, :, None] - self.knots[:, :-1]) / width.clamp_min(1e-06)).clamp(0, 1)
        encoded = encoded * (width > 1e-06)
        embedded = torch.einsum('bnk,nkd->bnd', encoded, self.numeric_weight)
        embedded = embedded.masked_fill(missing[:, :, None], 0).flatten(1)
        cats = []
        for j, c in enumerate(CATS):
            cats.append(self.embeddings[j](categorical[:, j]))
        return self.head(self.tabular(torch.cat([numeric, missing.float(), *cats, embedded], -1))).squeeze(-1)

class ContentRanker(nn.Module):
    """Independent content branch; base representations and logits are frozen inputs."""

    def __init__(self, prep, base_state, mode, collaborative_dim=0, collaborative_control=False):
        super().__init__()
        assert mode in MODES
        self.mode = mode
        self.collaborative_dim = collaborative_dim
        self.collaborative_control = collaborative_control
        cards = prep['cards']
        dims = [4 if c <= 4 else 8 if c <= 64 else 16 for c in cards]
        self.embeddings = nn.ModuleList([nn.Embedding(c + 2, d, padding_idx=0) for c, d in zip(cards, dims)])
        with torch.no_grad():
            for j, e in enumerate(self.embeddings):
                e.weight.copy_(base_state[f'embeddings.{j}.weight'])
        self.text = nn.Linear(384, 64)
        self.image = nn.Linear(512, 32)
        self.item_encoder = nn.Sequential(block(96 + sum(dims) + 16, 128, 0.0), block(128, 64, 0.0))
        self.source = nn.Embedding(3, 4)
        self.attention = nn.Sequential(nn.Linear(64 * 4 + 6, 64), nn.GELU(), nn.Linear(64, 1))
        self.history_projection = block(192, 64)
        self.head = nn.Sequential(block(64 * 5 + 9, 128), block(128, 64), nn.Linear(64, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        if collaborative_dim:
            # Keep all content initialization identical to the no-iALS model.
            old = self.head[0][0]
            first = nn.Linear(old.in_features + collaborative_dim, old.out_features)
            with torch.no_grad():
                first.weight.zero_()
                first.weight[:, :old.in_features].copy_(old.weight)
                first.bias.copy_(old.bias)
            self.head[0][0] = first

    def encode_item(self, item, catalog):
        ix = item['item'].long()
        tv = catalog['text_valid'][ix]
        iv = catalog['image_valid'][ix] & item['img'].bool()
        text_input = torch.where(tv[:, None], catalog['text'][ix], 0.0)
        image_input = torch.where(iv[:, None], catalog['image'][ix], 0.0)
        t = F.gelu(self.text(text_input)) * tv[:, None]
        image = F.gelu(self.image(image_input)) * iv[:, None]
        categories = [e(item['cat'][:, j].long()) for j, e in enumerate(self.embeddings)]
        return self.item_encoder(torch.cat([t, image, *categories, item['num'], item['miss'].float(), tv[:, None].float(), iv[:, None].float(), torch.where(tv, catalog['text_norm'][ix], 0.0)[:, None], torch.where(iv, catalog['image_norm'][ix], 0.0)[:, None]], 1))

    def read_history(self, q, batch, catalog):
        n = len(q)
        owner = batch['owner']
        source = batch['source']
        if not len(owner):
            return q.new_zeros(n, 64)
        e = self.encode_item(batch['event'], catalog)
        query = q[owner]
        score = self.attention(torch.cat([query, e, query * e, (query - e).abs(), self.source(source), batch['metadata']], 1)).squeeze(1)
        group = owner * 3 + source
        maximum = score.new_full((n * 3,), float('-inf')).scatter_reduce(0, group, score, reduce='amax', include_self=True)
        weights = (score - maximum[group]).exp()
        denominator = score.new_zeros(n * 3).index_add(0, group, weights)
        weights = weights / denominator[group].clamp_min(1e-12)
        pooled = e.new_zeros(n * 3, 64).index_add(0, group, weights[:, None] * e).view(n, 192)
        valid = batch['stats'][:, :3].sum(1) > 0
        return self.history_projection(pooled) * valid[:, None]

    def forward(self, batch, catalog):
        tab = batch['tab']
        n = len(tab)
        q = self.encode_item(batch['candidate'], catalog) if self.mode != 'capacity' else tab.new_zeros(n, 64)
        stats = batch['stats'] if self.mode in ['history_stats', 'history'] else tab.new_zeros(n, 9)
        h = self.read_history(q, batch, catalog) if self.mode == 'history' else tab.new_zeros(n, 64)
        valid = (stats[:, :3].sum(1) > 0)[:, None] if self.mode == 'history' else tab.new_zeros(n, 1)
        features = [tab, q, h, q * h, (q - h).abs() * valid, stats]
        if self.collaborative_dim:
            cf = batch['collaborative']
            features.append(torch.zeros_like(cf) if self.collaborative_control else cf)
        delta = self.head(torch.cat(features, 1)).squeeze(1)
        return batch['logit'] + delta


def load_ranker(bundle):
    cf = bundle.get('collaborative')
    model = ContentRanker(bundle['item_preprocessing'], bundle['base_bundle']['state_dict'],
                          bundle.get('mode', 'history'), cf['feature_count'] if cf else 0,
                          bundle.get('collaborative_control', False))
    model.load_state_dict(bundle['state_dict'])
    return model
