"""Small ranking models. Inputs are categorical fields, history and optional creative features."""

import torch
from torch import nn


def net(d, out=1):
    return nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, out))


class DIN(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.activation = net(4 * k)

    def forward(self, q, h, mask):
        q = q[:, None, :].expand_as(h)
        score = self.activation(torch.cat([q, h, q - h, q * h], -1))
        return (score * mask.unsqueeze(-1) * h).sum(1)


class Extraction(nn.Module):
    """One private expert per task and one shared expert. Intermediate shared gate sees all three."""

    def __init__(self, d, last=False):
        super().__init__()
        self.experts = nn.ModuleList(net(d, 16) for _ in range(3))
        self.gates = nn.ModuleList(
            nn.Linear(d, n) for n in ([2, 2] if last else [2, 2, 3])
        )

    def forward(self, x):
        e = [m(t) for m, t in zip(self.experts, x)]
        outputs = []
        for i, g in enumerate(self.gates):
            pool = [e[i], e[2]] if i < 2 else e
            weights = g(x[i]).softmax(-1)
            outputs.append((torch.stack(pool, 1) * weights.unsqueeze(-1)).sum(1))
        return outputs


class Ranker(nn.Module):
    def __init__(self, kind, vocab, fields, media=0, k=8):
        super().__init__()
        self.kind = kind
        self.emb = nn.Embedding(vocab, k, padding_idx=0)
        nn.init.normal_(self.emb.weight, std=0.1)
        with torch.no_grad():
            self.emb.weight[0].zero_()
        d = k * fields
        if kind == "deepfm":
            self.linear = nn.Embedding(vocab, 1, padding_idx=0)
            nn.init.zeros_(self.linear.weight)
        else:
            self.din = DIN(k)
            d += k
        if media:
            self.proj = nn.Linear(media, 16, bias=False)
            d += 16
        if kind == "ple":
            self.ple = nn.Sequential(Extraction(d), Extraction(16, last=True))
            self.heads = nn.ModuleList(nn.Linear(16, 1) for _ in range(2))
        else:
            self.click = net(d)
            if kind == "esmm":
                self.convert = net(d)

    def forward(self, x, h, media):
        v = self.emb(x)
        z = v.flatten(1)
        if self.kind == "deepfm":
            fm = 0.5 * (v.sum(1).square() - v.square().sum(1)).sum(1, keepdim=True)
            return (self.linear(x).sum(1) + fm + self.click(z)).sigmoid()
        if self.kind == "mean":
            interest = self.emb(h).sum(1) / h.ne(0).sum(1, keepdim=True).clamp(min=1)
        else:
            interest = self.din(v[:, 0], self.emb(h), h.ne(0))
        z = torch.cat([z, interest], 1)
        if hasattr(self, "proj"):
            z = torch.cat([z, self.proj(media)], 1)
        if self.kind in ("mean", "din"):
            return self.click(z).sigmoid()
        if self.kind == "ple":
            a, b = self.ple([z, z, z])
            click, cvr = self.heads[0](a), self.heads[1](b)
        else:
            click, cvr = self.click(z), self.convert(z)
        p = click.sigmoid()
        return torch.cat([p, p * cvr.sigmoid()], 1)
