"""Leakage, cold-start and factor/catalog alignment contracts for iALS."""
import copy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import pandas as pd
import torch
from avito_ctr.collaborative import CollaborativeFeatures, train_graph


class CollaborativeContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / 'catalog').mkdir()
        pd.DataFrame({'item_id': ['a', 'b', 'val_only']}).to_parquet(root / 'catalog/ids.parquet')
        self.data = SimpleNamespace(root=root, global_rows={'train': np.array([0, 1]), 'val': np.array([2]), 'test': np.array([3])},
            user=np.array([10, 10, 20, 20]), offsets=np.array([0, 4, 5, 7, 8]),
            hist={'item': np.array([0, 0, 1, 3, 1, 2, 0, 1])},
            hours=np.array([1., 2., 0., 3., 4., 5., 0., 1.]),
            pool={'item': np.array([0, 1, 2, 1])}, catalog={'text': torch.zeros(4, 384)})
        self.config = dict(factors=2, regularization=.1, confidence=20., iterations=4, seed=42, threads=1)

    def tearDown(self):
        self.tmp.cleanup()

    def test_graph_uses_train_only_deduplicates_and_excludes_hour_zero_and_padding(self):
        graph, known, audit = train_graph(self.data, 20.)
        np.testing.assert_array_equal(known, [0, 1])
        np.testing.assert_array_equal(graph.toarray(), [[20., 20.]])
        self.assertEqual(audit['hour_zero_excluded'], 1)
        other = copy.deepcopy(self.data)
        other.hist['item'][5:] = [1, 1, 0]
        other.hours[5:] = 999.
        changed, keys, _ = train_graph(other, 20.)
        np.testing.assert_array_equal(keys, known)
        np.testing.assert_array_equal(changed.toarray(), graph.toarray())

    def test_empty_unknown_and_new_device_fold_in(self):
        encoder, _, coverage = CollaborativeFeatures.fit(self.data, self.config)
        val, _ = encoder.raw_features(self.data, 'val')
        np.testing.assert_array_equal(val[0, :6], 0.)
        test, cov = encoder.raw_features(self.data, 'test')
        self.assertEqual(cov['usable_fraction'], 1.)
        self.assertGreater(np.linalg.norm(test[0, :2]), 0.)
        y = encoder.als.item_factors
        v = y[1]
        expected = np.linalg.solve(y.T @ y + 19. * np.outer(v, v) + .1 * np.eye(2), 20. * v)
        np.testing.assert_allclose(test[0, :2], expected, atol=1e-4, rtol=1e-4)

    def test_scaler_fits_only_train_and_catalog_reordering_is_safe(self):
        encoder, transformed, _ = CollaborativeFeatures.fit(self.data, self.config)
        raw, _ = encoder.raw_features(self.data, 'train')
        np.testing.assert_allclose(encoder.bundle['mean'], raw.mean(0), atol=1e-6)
        np.testing.assert_allclose(transformed, encoder.normalize(raw.copy()), atol=0.)
        before, _ = encoder.transform(self.data, 'test')
        reordered = copy.deepcopy(self.data)
        mapping = np.array([1, 2, 0, 3])
        reordered.hist['item'] = mapping[reordered.hist['item']]
        reordered.pool['item'] = mapping[reordered.pool['item']]
        other = CollaborativeFeatures(encoder.bundle, np.array(['val_only', 'a', 'b']))
        after, _ = other.transform(reordered, 'test')
        np.testing.assert_allclose(before, after, atol=0., rtol=0.)


if __name__ == '__main__':
    unittest.main()
