from collections import Counter, defaultdict

import torch
from torch import nn
from torch.nn import functional as F


def residual_quantize(x, codebooks):
    residual = x
    quantized = torch.zeros_like(x)
    indices = []
    for level in range(codebooks.shape[0]):
        book = codebooks[level]
        dist = (residual.unsqueeze(1) - book.unsqueeze(0)).pow(2).sum(-1)
        idx = dist.argmin(-1)
        selected = book[idx]
        quantized = quantized + selected
        residual = residual - selected
        indices.append(idx)
    return torch.stack(indices, dim=1), quantized


def make_semantic_ids(item_codes):
    groups = defaultdict(list)
    for item, code in item_codes.items():
        groups[code].append(item)
    out = {}
    for code, items in groups.items():
        for pos, item in enumerate(sorted(items)):
            out[item] = code + (pos,)
    return out


def beam_search(step, valid_ids, beam_size, k):
    if k <= 0 or beam_size <= 0 or not valid_ids:
        return []
    length = len(valid_ids[0])
    next_toks = defaultdict(set)
    for cid in valid_ids:
        for pos in range(length):
            next_toks[cid[:pos]].add(cid[pos])
    beam = [((), 0.0)]
    for pos in range(length):
        cand = []
        for prefix, score in beam:
            log_probs = torch.log_softmax(step(prefix), dim=0)
            for tok in next_toks[prefix]:
                cand.append((score + float(log_probs[tok]), prefix + (tok,)))
        cand.sort(key=lambda p: (-p[0], p[1]))
        beam = [(code, s) for s, code in cand[:beam_size]]
    beam.sort(key=lambda p: (-p[1], p[0]))
    return [code for code, _ in beam[:min(k, beam_size, len(valid_ids))]]


class RQVAE(nn.Module):
    def __init__(self, feature_dim, latent_dim, levels, entries):
        super().__init__()
        self.levels = levels
        self.beta = 0.25
        self.encoder = nn.Sequential(
            nn.Linear(feature_dim, latent_dim), nn.ReLU(),
            nn.Linear(latent_dim, latent_dim))
        self.codebooks = nn.Parameter(torch.empty(levels, entries, latent_dim))
        nn.init.normal_(self.codebooks, std=0.02)
        self.decoder = nn.Linear(latent_dim, feature_dim)

    def forward(self, features):
        z = self.encoder(features)
        residual = z
        quantized = torch.zeros_like(z)
        cb_loss = torch.zeros((), device=features.device)
        commit_loss = torch.zeros((), device=features.device)
        indices = []
        for level in range(self.levels):
            book = self.codebooks[level]
            dist = (residual.unsqueeze(1) - book.unsqueeze(0)).pow(2).sum(-1)
            idx = dist.argmin(-1)
            selected = book[idx]
            quantized = quantized + residual + (selected - residual).detach()
            cb_loss = cb_loss + (residual.detach() - selected).pow(2).sum(-1).mean()
            commit_loss = commit_loss + (residual - selected.detach()).pow(2).sum(-1).mean()
            residual = residual - selected.detach()
            indices.append(idx)
        rec = self.decoder(quantized)
        loss = F.mse_loss(rec, features) + cb_loss + self.beta * commit_loss
        return rec, torch.stack(indices, dim=1), loss


class Transformer(nn.Module):
    def __init__(self, vocab_size, hidden, layers, heads, dropout, max_len):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, hidden)
        self.pos = nn.Embedding(max_len, hidden)
        self.drop = nn.Dropout(dropout)
        enc = nn.TransformerEncoderLayer(hidden, heads, hidden * 4, dropout, 'gelu',
                                         batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers)
        dec = nn.TransformerDecoderLayer(hidden, heads, hidden * 4, dropout, 'gelu',
                                         batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec, layers)
        self.out = nn.Linear(hidden, vocab_size)

    def encode(self, src, src_pad=None):
        pos = torch.arange(src.size(1), device=src.device)
        x = self.drop(self.tok(src) + self.pos(pos))
        return self.encoder(x, src_key_padding_mask=src_pad)

    def decode(self, tgt, memory, tgt_mask=None, mem_pad=None):
        pos = torch.arange(tgt.size(1), device=tgt.device)
        x = self.drop(self.tok(tgt) + self.pos(pos))
        out = self.decoder(x, memory, tgt_mask=tgt_mask, memory_key_padding_mask=mem_pad)
        return self.out(out)


def next_item_examples(histories):
    for items in histories:
        for t, target in enumerate(items):
            yield items[:t], target


class TIGER:
    def __init__(self, seed=42, levels=3, entries=256, latent_dim=32, hidden=64,
                 layers=2, heads=2, dropout=0.1, max_items=30, rqvae_epochs=150,
                 rqvae_lr=1e-3, rqvae_batch=256, tf_lr=1e-3, tf_batch=64,
                 beam_size=50, device='cpu'):
        self.seed = seed
        self.device = torch.device(device)
        self.levels = levels
        self.entries = entries
        self.latent_dim = latent_dim
        self.hidden = hidden
        self.layers = layers
        self.heads = heads
        self.dropout = dropout
        self.max_items = max_items
        self.rqvae_epochs = rqvae_epochs
        self.rqvae_lr = rqvae_lr
        self.rqvae_batch = rqvae_batch
        self.tf_lr = tf_lr
        self.tf_batch = tf_batch
        self.beam_size = beam_size
        self.semantic_ids = {}
        self.item_by_id = {}
        self.valid_ids = []
        self.catalog_size = 0
        self.code_length = 0
        self.vocab_size = 0
        self.bos = 0
        self.max_group = 0
        self.codebook_usage = []
        self.collision_fraction = 0.0
        self.rqvae = None
        self.model = None

    def _tokens(self, item):
        return list(self.semantic_ids[item])

    def _history(self, history):
        known = [i for i in history if i in self.semantic_ids][-self.max_items:]
        toks = [self.bos]
        for item in known:
            toks.extend(self._tokens(item))
        return toks

    def fit(self, catalog, histories, epochs=1):
        torch.manual_seed(self.seed)
        items = sorted(catalog)
        self.catalog_size = len(items)
        feats = torch.tensor([catalog[i] for i in items], dtype=torch.float32,
                             device=self.device)
        dim = feats.shape[1]

        self.rqvae = RQVAE(dim, self.latent_dim, self.levels, self.entries).to(self.device)
        opt = torch.optim.Adam(self.rqvae.parameters(), lr=self.rqvae_lr)
        n = feats.shape[0]
        for _ in range(self.rqvae_epochs):
            order = torch.randperm(n, device=self.device)
            for start in range(0, n, self.rqvae_batch):
                batch = feats[order[start:start + self.rqvae_batch]]
                _, _, loss = self.rqvae(batch)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        self.rqvae.eval()

        with torch.no_grad():
            latent = self.rqvae.encoder(feats)
            base, _ = residual_quantize(latent, self.rqvae.codebooks)
        codes = {item: tuple(int(c) for c in base[i].tolist()) for i, item in enumerate(items)}
        self.semantic_ids = make_semantic_ids(codes)
        self.item_by_id = {code: item for item, code in self.semantic_ids.items()}
        self.valid_ids = sorted(self.item_by_id.keys())
        self.code_length = len(self.valid_ids[0])

        self.codebook_usage = [int(base[:, l].unique().numel()) for l in range(self.levels)]
        counts = Counter(codes.values())
        self.max_group = max(counts.values())
        self.collision_fraction = sum(1 for i in items if counts[codes[i]] > 1) / n

        self.vocab_size = max(self.entries, self.max_group) + 1
        self.bos = self.vocab_size - 1

        self.model = Transformer(self.vocab_size, self.hidden, self.layers, self.heads,
                                 self.dropout, self.max_items * self.code_length + 4)
        self.model = self.model.to(self.device)

        examples = []
        for hist, target in next_item_examples(histories):
            if not hist or target not in self.semantic_ids:
                continue
            hist = hist[-self.max_items:]
            src = tuple([self.bos] + [t for i in hist for t in self._tokens(i)])
            examples.append((src, tuple(self._tokens(target))))

        self._train(examples, epochs)
        self.model = self.model.cpu()
        return self

    def _train(self, examples, epochs):
        model = self.model
        opt = torch.optim.AdamW(model.parameters(), lr=self.tf_lr, weight_decay=0.01)
        length = self.code_length
        vocab = self.vocab_size
        for _ in range(epochs):
            model.train()
            order = torch.randperm(len(examples)).tolist()
            for start in range(0, len(examples), self.tf_batch):
                batch = [examples[i] for i in order[start:start + self.tf_batch]]
                src_len = max(len(s) for s, _ in batch)
                src = torch.zeros(len(batch), src_len, dtype=torch.long, device=self.device)
                pad = torch.ones(len(batch), src_len, dtype=torch.bool, device=self.device)
                tgt = torch.zeros(len(batch), length, dtype=torch.long, device=self.device)
                for i, (s, t) in enumerate(batch):
                    src[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)
                    pad[i, :len(s)] = False
                    tgt[i] = torch.tensor(t, dtype=torch.long, device=self.device)
                bos_col = torch.full((len(batch), 1), self.bos, dtype=torch.long,
                                     device=self.device)
                tgt_in = torch.cat([bos_col, tgt[:, :-1]], dim=1)
                mask = torch.triu(torch.full((length, length), float('-inf'),
                                             device=self.device), diagonal=1)
                memory = model.encode(src, pad)
                logits = model.decode(tgt_in, memory, mask, pad)
                loss = F.cross_entropy(logits.reshape(-1, vocab), tgt.reshape(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
        model.eval()

    @torch.no_grad()
    def recommend(self, history, k):
        n = min(k, self.catalog_size)
        if n <= 0:
            return []
        model = self.model
        model.eval()
        dev = next(model.parameters()).device
        src = torch.tensor([self._history(history)], dtype=torch.long, device=dev)
        memory = model.encode(src)

        def step(prefix):
            tgt = torch.tensor([[self.bos] + list(prefix)], dtype=torch.long, device=dev)
            w = tgt.size(1)
            mask = torch.triu(torch.full((w, w), float('-inf'), device=dev), diagonal=1)
            return model.decode(tgt, memory, mask)[0, -1]

        codes = beam_search(step, self.valid_ids, self.beam_size, n)
        beam = self.beam_size
        while len(codes) < n and beam < len(self.valid_ids):
            beam = min(beam * 2, len(self.valid_ids))
            codes = beam_search(step, self.valid_ids, beam, n)
        return [self.item_by_id[c] for c in codes[:n]]
