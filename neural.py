"""Optional CPU benchmark. Both models use the same event splits as travel.py."""
import copy
import json
import sys

import faiss
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from travel import prepare

FIELDS = ("ctx_dest_id", "ctx_party_type", "ctx_is_package", "ctx_user_country")


class Towers(nn.Module):
    def __init__(self, vocab, items):
        super().__init__()
        self.context = nn.Sequential(nn.Embedding(vocab, 16, padding_idx=0),
                                     nn.Flatten(), nn.Linear(16*len(FIELDS), 32),
                                     nn.ReLU(), nn.Linear(32, 16))
        self.item = nn.Sequential(nn.Embedding(items, 16), nn.Linear(16, 16))

    def forward(self, q):
        return self.context(q) @ self.item(torch.arange(self.item[0].num_embeddings)).T


class DeepFM(nn.Module):
    """Shared embeddings for continuous fields and a categorical candidate."""
    def __init__(self, n, items):
        super().__init__()
        self.fields = nn.Parameter(torch.randn(n, 8)*.1)
        self.item = nn.Embedding(items, 8)
        self.linear = nn.Linear(n, 1)
        self.bias = nn.Embedding(items, 1)
        nn.init.zeros_(self.bias.weight)
        self.deep = nn.Sequential(nn.Linear((n+1)*8, 32), nn.ReLU(),
                                  nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x, ids):
        e = torch.cat([x.unsqueeze(-1)*self.fields, self.item(ids).unsqueeze(-2)], dim=-2)
        fm = .5*(e.sum(-2).square()-e.square().sum(-2)).sum(-1)
        return fm+(self.linear(x)+self.bias(ids)+self.deep(e.flatten(-2))).squeeze(-1)


def metrics(ids, target):
    hits = ids == target[:, None]
    return dict(recall20=hits.any(1).mean().item(),
                hit10=hits[:, :10].any(1).mean().item(),
                ndcg10=(hits[:, :10] / np.log2(np.arange(2, 12))).sum(1).mean().item())


def train(model, data, tower):
    opt = torch.optim.AdamW(model.parameters(), lr=.008)
    best = -1
    q, x, ids, y = data[0]
    for epoch in range(1, 13):
        model.train()
        for b in torch.randperm(len(y)).split(256):
            if tower:
                loss = F.cross_entropy(model(q[b]), y[b])
            else:
                labels = (ids[b] == y[b, None]).float()
                loss = F.binary_cross_entropy_with_logits(model(x[b], ids[b]), labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
        score = predict(model, data[1], tower)["ndcg10"]
        if score > best:
            best, state, selected = score, copy.deepcopy(model.state_dict()), epoch
    model.load_state_dict(state)
    return dict(epoch=selected, **predict(model, data[2], tower))


@torch.no_grad()
def predict(model, batch, tower):
    model.eval()
    q, x, ids, y = batch
    if tower:
        vectors = model.item(torch.arange(model.item[0].num_embeddings)).numpy()
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        _, ranked = index.search(model.context(q).numpy(), 20)
    else:
        order = model(x, ids).argsort(dim=1, descending=True, stable=True)
        ranked = ids.gather(1, order).numpy()
    return metrics(ranked, y.numpy())


def run(path):
    torch.set_num_threads(2)
    faiss.omp_set_num_threads(2)
    torch.manual_seed(17)
    events = [[], [], []]
    groups, _, cuts, _ = prepare(path, observer=lambda i, r, ids: events[i].append(r))
    vocab = {k: i+1 for i, k in enumerate(sorted({(f, r[f]) for r in events[0] for f in FIELDS}))}
    items = {a: i for i, a in enumerate(sorted({r["item_id"] for r in events[0]}))}
    data = []
    for rows, gs in zip(events, groups):
        q = torch.tensor([[vocab.get((f, r[f]), 0) for f in FIELDS] for r in rows])
        x = torch.tensor(np.stack([g[0] for g in gs]), dtype=torch.float32)
        ids = torch.tensor([[items[a] for a in g[3]] for g in gs])
        y = torch.tensor([items.get(r["item_id"], -1) for r in rows])
        data.append((q, torch.log1p(100*x), ids, y))
    return dict(requests=list(map(len, events)), cutoffs=cuts, classes=len(items),
                destination=metrics(data[2][2].numpy(), data[2][3].numpy()),
                towers=train(Towers(len(vocab)+1, len(items)), data, True),
                deepfm=train(DeepFM(6, len(items)), data, False))


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1]), indent=2))
