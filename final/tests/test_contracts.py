"""Behavioral leakage and inference-contract tests; no dataset is required."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import pandas as pd
import torch
from avito_ctr.history import self_test as history_contract
from avito_ctr.features.target import _self_test as target_contract
from avito_ctr.features.online import build_online_features, strict_context
from avito_ctr.features.request import request_features
from avito_ctr.features.listing import history_features
from avito_ctr.inference import validate_submission
from avito_ctr.models import ContentRanker

def fixture():
    return pd.DataFrame(dict(row_id=['a', 'b', 'c', 'd', 'e'], user_id=['u', 'u', 'u', 'u', 'v'], session_id=['s', 's', 'z', 'z', 'other'], request_id=['r1', 'r1', 'r2', 'r3', 'r4'], item_id=['i', 'j', 'i', 'j', 'x'], category=['c'] * 5, brand=['b'] * 5, price=[100.0, 200.0, 300.0, 400.0, 500.0], day_index=[0] * 5, hour=[0] * 5, minute=[1, 1, 2, 4, 0]))

class Contracts(unittest.TestCase):

    def test_strict_history_full_device_prefix_and_permutation(self):
        history_contract()

    def test_target_labels_and_own_fold_excluded(self):
        target_contract()

    def test_online_counts_future_and_ties(self):
        d = fixture()
        full, _ = build_online_features(d, d.iloc[:0])
        np.testing.assert_array_equal(full.uo_user_n_prev, [0, 0, 2, 3, 0])
        for rows in [[0, 1, 4], [0, 1, 2, 4]]:
            prefix, _ = build_online_features(d.iloc[rows], d.iloc[:0])
            pd.testing.assert_frame_equal(prefix, full.iloc[rows])
        changed = d.copy()
        changed.loc[3, 'price'] = 999999
        other, _ = build_online_features(changed, changed.iloc[:0])
        pd.testing.assert_frame_equal(full.iloc[:3], other.iloc[:3])
        shuffled, _ = build_online_features(d.sample(frac=1, random_state=8), d.iloc[:0])
        pd.testing.assert_frame_equal(full.sort_index(), shuffled.sort_index())

    def test_session_no_same_minute_and_cross_session_reset(self):
        out = strict_context(fixture())
        np.testing.assert_array_equal(out.c_n_prev, [0, 0, 0, 1, 0])
        self.assertTrue(np.isnan(out.c_price_mean_prev.iloc[0]))
        self.assertEqual(out.c_price_mean_prev.iloc[3], 300.0)

    def test_request_composition_and_label_independence(self):
        d = fixture()
        f = request_features(d)
        np.testing.assert_array_equal(f.req_n, [2, 2, 1, 1, 1])
        np.testing.assert_allclose(f.bq_price_rank, [0.5, 1, 1, 1, 1])
        pd.testing.assert_frame_equal(f, request_features(d.assign(clicked=[0, 1, 0, 1, 0])))

    def test_empty_supplied_history(self):
        d = fixture().iloc[:2].copy()
        d['history'] = [[], []]
        d['subcategory'] = 'x'
        d['image_count'] = 0
        f = history_features(d)
        np.testing.assert_array_equal(f.h_is_empty, [1, 1])
        np.testing.assert_array_equal(f.h_same_item, [0, 0])

    def test_submission_rejects_misalignment_nan_duplicates(self):
        good = pd.DataFrame({'row_id': ['x', 'y'], 'click_probability': [0.1, 0.2]})
        validate_submission(good, ['x', 'y'])
        for bad in [good.iloc[::-1], good.assign(click_probability=[np.nan, 0.5]), good.assign(row_id=['x', 'x'])]:
            with self.assertRaises(ValueError):
                validate_submission(bad, ['x', 'y'])

    def test_empty_history_is_zero_and_masked_modalities_ignored(self):
        prep = dict(cards=[1] * 23)
        state = {f'embeddings.{i}.weight': torch.zeros(3, 4) for i in range(23)}
        torch.manual_seed(42)
        model = ContentRanker(prep, state, 'history').eval()
        item = dict(item=torch.tensor([0]), cat=torch.ones(1, 23, dtype=torch.int16), num=torch.zeros(1, 6), miss=torch.ones(1, 6, dtype=torch.bool), img=torch.tensor([False]))
        cat = dict(text=torch.randn(1, 384), image=torch.randn(1, 512), text_valid=torch.tensor([False]), image_valid=torch.tensor([True]), text_norm=torch.tensor([99.0]), image_norm=torch.tensor([99.0]))
        with torch.no_grad():
            q = model.encode_item(item, cat)
            cat['text'] *= 100
            cat['image'] *= 100
            cat['text_norm'] *= 100
            cat['image_norm'] *= 100
            torch.testing.assert_close(q, model.encode_item(item, cat), rtol=0, atol=0)
            h = model.read_history(q, dict(owner=torch.tensor([], dtype=torch.int64), source=torch.tensor([], dtype=torch.int64)), cat)
        torch.testing.assert_close(h, torch.zeros_like(h), rtol=0, atol=0)
if __name__ == '__main__':
    unittest.main()
