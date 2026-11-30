import unittest

import pandas as pd

from experiment_utils import (INVALID, choose_threshold, generator_metrics,
                              parse_label, review_metrics)


class ProtocolTests(unittest.TestCase):
    def test_strict_json(self):
        self.assertEqual(parse_label(' {"label":"neutral"}\n'), "neutral")
        invalid = ['{"label":"negative","label":"positive"}',
                   '{"label":"positive","x":1}', '[]', 'null',
                   '[["label","positive"]]', '{"label":["positive"]}',
                   '```json\n{"label":"positive"}\n```',
                   '{"label":"positive"} trailing', '{"label":"unknown"}',
                   '{"label":NaN}', '{"label ":"positive"}']
        for text in invalid:
            with self.subTest(text=text):
                self.assertEqual(parse_label(text), INVALID)

    def test_invalid_f1_and_missing_class(self):
        frame = pd.DataFrame({"label": ["negative", "neutral", "positive"],
                              "prediction": [INVALID, "neutral", "positive"]})
        scores = generator_metrics(frame)
        self.assertAlmostEqual(scores["macro_f1"], 2 / 3)
        self.assertAlmostEqual(scores["macro_f1_valid"], 2 / 3)
        self.assertAlmostEqual(scores["valid_fraction"], 2 / 3)
        frame["prediction"] = INVALID
        scores = generator_metrics(frame)
        self.assertEqual(scores["macro_f1"], 0)
        self.assertIsNone(scores["macro_f1_valid"])

    def test_threshold_tie_and_fallback(self):
        frame = pd.DataFrame([
            {"threshold": .1, "sent": 4, "precision": .8, "recall": .9},
            {"threshold": .2, "sent": 4, "precision": .8, "recall": .9},
            {"threshold": .3, "sent": 2, "precision": 1., "recall": .5}])
        self.assertEqual(choose_threshold(frame), (.2, "precision_at_least_0.80"))
        frame["precision"] = .7
        self.assertEqual(choose_threshold(frame), (.2, "fallback_max_precision"))
        frame["sent"] = 0
        self.assertEqual(choose_threshold(frame), (None, "no_candidates"))

    def test_no_sent_and_inclusive_threshold(self):
        result = review_metrics(["negative", "positive"], [.1, .2], .5)
        self.assertIsNone(result["precision"])
        self.assertEqual(result["recall"], 0)
        self.assertEqual(result["fn"], 1)
        result = review_metrics(["negative", "positive"], [.5, .49], .5)
        self.assertEqual(result["tp"], 1)
        self.assertEqual(result["fp"], 0)


if __name__ == "__main__":
    unittest.main()
