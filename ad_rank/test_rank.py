import unittest

import numpy as np
import pandas as pd
import torch

from models import Ranker
from train import histories, prepare


class RankingTests(unittest.TestCase):
    def test_bid_order(self):
        from rank import rank

        self.assertEqual(
            rank([[0.12, 0.006], [0.06, 0.012]], [20, 15]), [(1, 180.0), (0, 120.0)]
        )
        with self.assertRaises(ValueError):
            rank([[0.1, 0.2]], [1])

    def test_strict_past(self):
        df = pd.DataFrame(
            dict(timestamp=[1, 1, 2, 3, 4], uid=[1, 1, 2, 1, 1], click=[1, 1, 1, 0, 1])
        )
        h = histories(df, [2, 3, 4, 5, 6], 2)
        np.testing.assert_array_equal(h, [[0, 0], [0, 0], [0, 0], [2, 3], [2, 3]])

    def test_split_and_labels(self):
        df = pd.DataFrame(
            dict(
                timestamp=range(5),
                uid=[10, 8, 9, 10, 8],
                campaign=[17, 4, 5, 17, 17],
                click=[1, 0, 1, 0, 1],
                conversion=[1, 1, 0, 0, 1],
            )
        )
        (x, h, y), parts, _, _ = prepare(df, ["campaign"])
        self.assertEqual([s.tolist() for s in parts], [[0, 3], [1, 4], [2]])
        self.assertEqual(x[1].item(), x[2].item())
        self.assertNotEqual(x[1].item(), x[0].item())
        self.assertEqual(y[:, 1].tolist(), [1, 0, 0, 0, 1])

    def test_funnel_and_gradients(self):
        for name in ["deepfm", "mean", "din", "esmm", "ple"]:
            model = Ranker(name, 6, 2)
            p = model(
                torch.tensor([[1, 3], [2, 4]]), torch.tensor([[0, 0], [1, 0]]), None
            )
            if name in ["esmm", "ple"]:
                self.assertTrue((p[:, 1] <= p[:, 0]).all())
            p.sum().backward()
            self.assertTrue(torch.isfinite(model.emb.weight.grad).all())
            self.assertEqual(model.emb.weight.grad[0].abs().sum().item(), 0)

    def test_padding(self):
        model = Ranker("din", 5, 1)
        x = torch.tensor([[1]])
        torch.testing.assert_close(
            model(x, torch.tensor([[2]]), None),
            model(x, torch.tensor([[2, 0, 0]]), None),
        )


if __name__ == "__main__":
    unittest.main()
