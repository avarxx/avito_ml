import argparse
import json
import time
from pathlib import Path

import torch

from run import load_data, evaluate


def trace_beam(tiger, history, target):
    dev = next(tiger.model.parameters()).device
    src = torch.tensor([tiger._history(history)], dtype=torch.long, device=dev)
    memory = tiger.model.encode(src)

    def step(prefix):
        tgt = torch.tensor([[tiger.bos] + list(prefix)], dtype=torch.long, device=dev)
        w = tgt.size(1)
        mask = torch.triu(torch.full((w, w), float('-inf'), device=dev), diagonal=1)
        return tiger.model.decode(tgt, memory, mask)[0, -1]

    beam = [((), 0.0)]
    trace = []
    for pos in range(tiger.code_length):
        cand = []
        for prefix, score in beam:
            log_probs = torch.log_softmax(step(prefix), dim=0)
            toks = {cid[pos] for cid in tiger.valid_ids if cid[:pos] == prefix}
            for tok in toks:
                cand.append((score + float(log_probs[tok]), prefix + (tok,)))
        cand.sort(key=lambda p: (-p[0], p[1]))
        beam = [(c, s) for s, c in cand[:tiger.beam_size]]
        alive = any(c[:pos + 1] == target[:pos + 1] for c, _ in beam)
        trace.append({'step': pos + 1, 'prefix': list(target[:pos + 1]), 'in_beam': alive})
    return trace


def rank_of(item, ranked):
    return ranked.index(item) + 1 if item in ranked else None


def analyze(tiger, catalog, queries, split, index, checkpoints):
    from seq_baselines import load_baseline
    baseline = load_baseline('bert4rec', checkpoints, catalog)
    hist, target = queries[split][index]
    tiger_top = tiger.recommend(hist, 10)
    bert_top = baseline.recommend(hist, 10)
    return {
        'split': split,
        'index': index,
        'history_length': len(hist),
        'history_last_10': hist[-10:],
        'target': target,
        'target_semantic_code': list(tiger.semantic_ids[target]),
        'tiger_rank': rank_of(target, tiger_top),
        'bert4rec_rank': rank_of(target, bert_top),
        'tiger_top10': tiger_top,
        'bert4rec_top10': bert_top,
        'beam_trace': trace_beam(tiger, hist, tiger.semantic_ids[target]),
    }


def main():
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=('baseline', 'tiger', 'bert4rec'), default='baseline')
    p.add_argument('--data-dir', type=Path, default=root / 'data')
    p.add_argument('--checkpoint-dir', type=Path, default=root / 'checkpoints')
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--split', choices=('val', 'test', 'both'), default='val')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--levels', type=int, default=3)
    p.add_argument('--entries', type=int, default=256)
    p.add_argument('--latent-dim', type=int, default=32)
    p.add_argument('--hidden', type=int, default=64)
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--heads', type=int, default=2)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--max-items', type=int, default=30)
    p.add_argument('--rqvae-epochs', type=int, default=150)
    p.add_argument('--beam-size', type=int, default=50)
    p.add_argument('--device', type=str, default='cpu')
    p.add_argument('--analyze-split', type=str, default='test')
    p.add_argument('--analyze-index', type=int, default=0)
    args = p.parse_args()

    splits = ('val', 'test') if args.split == 'both' else (args.split,)
    wanted = list(dict.fromkeys([*splits, args.analyze_split]))
    catalog, histories, queries = load_data(args.data_dir, tuple(wanted))

    t0 = time.perf_counter()
    if args.model == 'bert4rec':
        from seq_baselines import load_baseline
        model = load_baseline(args.model, args.checkpoint_dir, catalog)
    elif args.model == 'tiger':
        from submission import TIGER
        model = TIGER(seed=args.seed, levels=args.levels, entries=args.entries,
                      latent_dim=args.latent_dim, hidden=args.hidden, layers=args.layers,
                      heads=args.heads, dropout=args.dropout, max_items=args.max_items,
                      rqvae_epochs=args.rqvae_epochs, beam_size=args.beam_size,
                      device=args.device).fit(catalog, histories, epochs=args.epochs)
    else:
        from run import Popularity
        model = Popularity().fit(catalog, histories)
    fit = time.perf_counter() - t0

    t0 = time.perf_counter()
    scores = {name: evaluate(model, queries[name], catalog) for name in splits}
    ev = time.perf_counter() - t0

    result = {'model': args.model, 'seed': args.seed, 'epochs': args.epochs,
              'split': args.split, 'device': args.device,
              'fit_seconds': round(fit, 3), 'eval_seconds': round(ev, 3),
              'metrics': scores}
    if args.model == 'tiger':
        result['diagnostics'] = {
            'levels': model.levels, 'entries': model.entries,
            'code_length': model.code_length, 'codebook_usage': model.codebook_usage,
            'max_group': model.max_group,
            'collision_fraction': round(model.collision_fraction, 6),
            'vocab_size': model.vocab_size, 'latent_dim': model.latent_dim,
            'hidden': model.hidden, 'layers': model.layers, 'heads': model.heads,
            'max_items': model.max_items, 'rqvae_epochs': model.rqvae_epochs,
            'beam_size': model.beam_size}
        if args.analyze_split in queries:
            result['example_query'] = analyze(model, catalog, queries, args.analyze_split,
                                              args.analyze_index, args.checkpoint_dir)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
