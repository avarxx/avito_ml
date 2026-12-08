"""Train-only vocabulary LightGBM comparator on the same 117 features."""
from pathlib import Path
import lightgbm as lgb
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss
from .schema import CATS
from .utils import write_json, validate_cache_data

def train_lgbm(cache, data_dir, output):
    validate_cache_data(cache, data_dir)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    tr, va = [pd.read_parquet(Path(cache) / f'{s}_features.parquet') for s in ['train', 'val']]
    ytr, yva = [pd.read_parquet(Path(data_dir) / f'{s}.parquet', columns=['clicked']).clicked for s in ['train', 'val']]
    vocab = {}
    for c in CATS:
        vocab[c] = {v: i for i, v in enumerate(sorted(tr[c].astype(str).unique()))}
        for frame in [tr, va]:
            frame[c] = frame[c].astype(str).map(vocab[c]).fillna(-1).astype('int32')
    params = dict(objective='binary', metric='auc', learning_rate=0.03, num_leaves=63, min_data_in_leaf=500, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5, num_threads=4, seed=42, verbosity=-1)
    model = lgb.train(params, lgb.Dataset(tr, ytr, categorical_feature=CATS), num_boost_round=5000, valid_sets=[lgb.Dataset(va, yva, categorical_feature=CATS)], callbacks=[lgb.early_stopping(150), lgb.log_evaluation(100)])
    score = model.predict(va)
    model.save_model(str(output / 'model.txt'))
    write_json(output / 'vocab.json', vocab)
    rows = pd.read_parquet(Path(cache) / 'val_rows.parquet')
    rows['click_probability'] = score
    rows.to_csv(output / 'val_predictions.csv', index=False)
    result = dict(auc=float(roc_auc_score(yva, score)), logloss=float(log_loss(yva, score)), best_iteration=model.best_iteration, params=params, note='Clean comparator uses train-only vocabulary; historical benchmark used train+val vocabulary without labels')
    write_json(output / 'metrics.json', result)
    return result
