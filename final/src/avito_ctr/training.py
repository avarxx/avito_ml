"""Reproducible two-stage training. The saved delivery model is never overwritten."""
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, log_loss
from .dataset import Dataset
from .models import AttributePLE, ContentRanker, load_ranker
from .inference import predict_model
from .utils import write_json, source_digest, sha256, validate_cache_data

@torch.no_grad()
def predict_base(model, data, n):
    model.eval()
    return np.concatenate([model(data.tabular_batch('val', slice(i, min(i + 4096, n)))).sigmoid().numpy() for i in range(0, n, 4096)])

def train(cache, data_dir, output, config, smoke=False, base_checkpoint=None):
    validate_cache_data(cache, data_dir)
    cfg = json.loads(Path(config).read_text())
    seed = cfg['seed']
    torch.set_num_threads(cfg['threads'])
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use an empty output directory; preserved weights must not be overwritten')
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    data = Dataset(cache)
    labels = pd.read_parquet(Path(data_dir) / 'val.parquet', columns=['row_id', 'clicked'])
    if not labels.row_id.equals(data.rows['val'].row_id):
        raise ValueError('Validation row mismatch')
    n = min(4096, len(data.rows['train'])) if smoke else len(data.rows['train'])
    nv = min(4096, len(labels)) if smoke else len(labels)
    yt = torch.from_numpy(data.rows['train'].clicked.to_numpy('float32'))
    yv = labels.clicked.to_numpy()[:nv]
    trace = []
    provenance = dict(config=cfg, smoke=smoke, code=source_digest(), cache_manifest_sha256=sha256(Path(cache) / 'manifest.json'))
    collaborative = None
    coverage = {}
    if cfg.get('collaborative'):
        from .collaborative import CollaborativeFeatures
        encoder, values, coverage['train'] = CollaborativeFeatures.fit(data, cfg['collaborative'])
        collaborative = encoder.bundle
        data.collaborative['train'] = torch.from_numpy(values)
        values, coverage['val'] = encoder.transform(data, 'val')
        data.collaborative['val'] = torch.from_numpy(values)
        write_json(output / 'collaborative_audit.json', dict(fit=collaborative['fit_audit'], coverage=coverage))
        print(json.dumps(dict(stage='ials_ready', fit=collaborative['fit_audit'], coverage=coverage)), flush=True)
    if base_checkpoint:
        base = torch.load(base_checkpoint, map_location='cpu', weights_only=False)
        for key in ['median', 'mean', 'std', 'knots']:
            np.testing.assert_array_equal(data.prep[key], base['preprocessing'][key])
        if data.prep['vocab'] != base['preprocessing']['vocab']:
            raise ValueError('Base vocabulary mismatch')
        torch.save(base, output / 'ple.pt')
        provenance['base_checkpoint_sha256'] = sha256(base_checkpoint)
    for stage in ['ple', 'history']:
        if stage == 'ple' and base_checkpoint:
            continue
        torch.manual_seed(seed)
        np.random.seed(seed)
        if stage == 'ple':
            model = AttributePLE(data.prep)
            best = -1.0
        else:
            base = torch.load(output / 'ple.pt', map_location='cpu', weights_only=False)
            data.set_base(base, splits=['train', 'val'])
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = ContentRanker(data.item_prep, base['state_dict'], cfg.get('mode', 'history'),
                                  collaborative['feature_count'] if collaborative else 0,
                                  cfg.get('collaborative_control', False))
            initial_content_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best = float(roc_auc_score(yv, data.base['val']['logit'][:nv].sigmoid().numpy()))
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
        order = np.arange(n)
        wait = 0
        best_epoch = 0

        def save(epoch, auc):
            b = dict(state_dict={k: v.detach().clone() for k, v in model.state_dict().items()}, seed=seed, epoch=epoch, auc=auc, provenance=provenance)
            if stage == 'ple':
                b['preprocessing'] = data.prep
            else:
                b.update(base_bundle=base, item_preprocessing=data.item_prep, mode=model.mode, baseline_frozen=True)
                if collaborative:
                    b.update(collaborative=collaborative, collaborative_control=model.collaborative_control,
                             architecture='ple_content_attention_ials',
                             training_scope='joint content encoder, attention, head; frozen PLE and iALS factors')
            torch.save(b, output / f'{stage}.pt')
        if stage == 'history':
            save(0, best)
        fixed_epochs = cfg.get('history_epochs') if stage == 'history' else None
        for epoch in range(1, (1 if smoke else fixed_epochs or cfg['max_epochs']) + 1):
            begin = time.monotonic()
            np.random.default_rng(seed + epoch - 1).shuffle(order)
            model.train()
            total = 0.0
            for i in range(0, n, cfg['batch_size']):
                rows = order[i:i + cfg['batch_size']]
                optimizer.zero_grad(set_to_none=True)
                if stage == 'ple':
                    z = model(data.tabular_batch('train', rows))
                else:
                    z = model(data.batch('train', rows, history=model.mode == 'history'), data.catalog)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(z, yt[rows])
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite loss')
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip'])
                if not torch.isfinite(norm):
                    raise RuntimeError('Non-finite gradient')
                optimizer.step()
                total += loss.item() * len(rows)
            scores = predict_base(model, data, nv) if stage == 'ple' else predict_model(model, data, 'val', 1024, limit=nv)
            auc = float(roc_auc_score(yv, scores))
            if fixed_epochs or auc > best + cfg['min_delta']:
                best, best_epoch, wait = (auc, epoch, 0)
                save(epoch, auc)
            else:
                wait += 1
            row = dict(stage=stage, epoch=epoch, loss=total / n, auc=auc, val_logloss=float(log_loss(yv, scores)), seconds=round(time.monotonic() - begin, 2), rows=n, batches=(n + cfg['batch_size'] - 1) // cfg['batch_size'])
            trace.append(row)
            write_json(output / 'progress.json', dict(status='running', epochs=trace))
            print(json.dumps(row), flush=True)
            if not fixed_epochs and wait >= cfg['patience']:
                break
        write_json(output / f'{stage}_metrics.json', dict(auc=best, best_epoch=best_epoch, epochs=[r for r in trace if r['stage'] == stage]))
    retained = torch.load(output / 'history.pt', map_location='cpu', weights_only=False)
    restored = load_ranker(retained)
    scores = predict_model(restored, data, 'val', 1024, limit=nv)
    pd.DataFrame({'row_id': data.rows['val'].row_id[:nv], 'click_probability': scores}).to_csv(output / 'val_predictions.csv', index=False)
    result = dict(status='complete', smoke=smoke, train_rows=n, val_rows=nv, auc=float(roc_auc_score(yv, scores)), logloss=float(log_loss(yv, scores)), seconds=round(time.monotonic() - started, 2), epochs=trace, provenance=provenance,
                  collaborative_coverage=coverage, trainable_parameters=sum(p.numel() for p in restored.parameters()),
                  checkpoint_sha256=sha256(output / 'history.pt'),
                  history_protocol='fixed final epoch' if cfg.get('history_epochs') else 'validation early stopping')
    result['updated_parameter_groups'] = {
        prefix: any(not torch.equal(value, initial_content_state[key]) for key, value in retained['state_dict'].items() if key.startswith(prefix))
        for prefix in ['embeddings.', 'text.', 'image.', 'item_encoder.', 'source.', 'attention.', 'history_projection.', 'head.']}
    write_json(output / 'metrics.json', result)
    write_json(output / 'progress.json', dict(status='complete', auc=result['auc']))
    return {k: v for k, v in result.items() if k not in ['epochs', 'provenance']}
