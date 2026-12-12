import importlib.util
import unittest
import numpy as np


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("faiss"),
                     "optional neural dependencies")
class NeuralTests(unittest.TestCase):
    def test_misses_and_discount(self):
        from neural import metrics
        m = metrics(np.tile(np.arange(20), (3, 1)), np.array([1, 15, 21]))
        self.assertAlmostEqual(m["ndcg10"], 1/(3*np.log2(3)))
        self.assertAlmostEqual(m["recall20"], 2/3)
        self.assertAlmostEqual(m["hit10"], 1/3)

    def test_exact_ip(self):
        import torch
        import faiss
        from neural import Towers
        torch.manual_seed(17)
        model = Towers(10, 25)
        q = torch.randint(1, 10, (4, 4))
        index = faiss.IndexFlatIP(16)
        index.add(model.item(torch.arange(25)).detach().numpy())
        _, ids = index.search(model.context(q).detach().numpy(), 20)
        np.testing.assert_array_equal(ids, model(q).topk(20).indices.numpy())

    def test_fm_identity(self):
        import torch
        from neural import DeepFM
        model = DeepFM(2, 4)
        x, ids = torch.randn(3, 4, 2), torch.arange(4).expand(3, 4)
        a, b = (x.unsqueeze(-1)*model.fields).unbind(-2)
        c = model.item(ids)
        expected = (a*b+a*c+b*c).sum(-1)
        other = model.linear(x)+model.bias(ids)+model.deep(torch.cat([a,b,c], -1))
        torch.testing.assert_close(model(x, ids), expected+other.squeeze(-1))
