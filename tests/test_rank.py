import unittest
import tempfile
from pathlib import Path
import numpy as np
from demo import generate
from hotel import features, replay
from ranker import diversify, fit, evaluate


class RankingTests(unittest.TestCase):
    def test_no_leak(self):
        r = dict(price_usd="NULL", prop_review_score="nan")
        x = features([r])
        self.assertTrue(np.isfinite(x).all())
        r.update(position=1, click_bool=1, booking_bool=1, gross_bookings_usd=500)
        np.testing.assert_array_equal(x, features([r]))

    def test_order(self):
        groups = [(np.array([[0.], [1.]]), np.array([1,5]), np.array([5,1]), [1,2])]
        self.assertEqual(evaluate(groups, fit(groups, .01))["ndcg10"], 1)

    def test_diversity(self):
        self.assertEqual(diversify(range(3), [1,1,2], 2), [0,2,1])

    def test_replay(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"test.csv"
            generate(p)
            result = replay(p, 300)
            self.assertEqual(result["requests"], [210,45,45])
            self.assertEqual(len(set(result["example_top10"])), 10)

    def test_missed_target_counts_as_zero(self):
        groups = [(None, np.zeros(3), np.ones(1), [1, 2, 3])]
        self.assertEqual(evaluate(groups)["ndcg10"], 0)

    def test_group_predictions(self):
        from ranker import tree_scores

        class Model:
            def predict(self, x, **kwargs):
                return x[:, 0]

        groups = [(np.arange(n)[:, None], np.zeros(n)) for n in (2, 3)]
        scores = tree_scores(Model(), groups)
        self.assertEqual([s.tolist() for s in scores], [[0, 1], [0, 1, 2]])
