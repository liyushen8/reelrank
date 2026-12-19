"""Run from ad_rank/. Split by user, keep only strictly earlier clicks."""

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, roc_auc_score

from models import Ranker

FIELDS = ["campaign"] + [f"cat{i}" for i in range(1, 10)]


def histories(df, ids, width=8):
    past = defaultdict(lambda: deque(maxlen=width))
    result = np.zeros((len(df), width), dtype=np.int64)
    for i, (uid, t, c) in enumerate(zip(df.uid, df.timestamp, df.click)):
        if uid in past:
            items = [v for time, v in past[uid] if time < t]
            result[i, : len(items)] = items
        if c:
            past[uid].append((t, ids[i]))
    return result


def prepare(df, fields):
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    if not df[["click", "conversion"]].isin([0, 1]).all().all():
        raise ValueError("binary labels required")
    bucket = df.uid.to_numpy() % 10
    splits = [np.flatnonzero(mask) for mask in (bucket < 8, bucket == 8, bucket == 9)]
    cols = []
    offset = 1
    for field in fields:
        values = pd.Index(df[field].iloc[splits[0]].unique())
        # Each field gets a separate unknown ID. Zero is reserved for padding.
        ids = values.get_indexer(df[field]) + 1 + offset
        cols.append(ids)
        offset += 1 + len(values)
    x = np.stack(cols, axis=1)
    h = histories(df, x[:, 0])
    y = np.stack([df.click, df.click * df.conversion], axis=1).astype("float32")
    return list(map(torch.from_numpy, [x, h, y])), splits, offset, df


def evaluate(y, p):
    out = {}
    for j in range(p.shape[1]):
        a, b = y[:, j], p[:, j]
        out[["ctr", "joint"][j]] = [
            round(roc_auc_score(a, b), 6),
            round(log_loss(a, b), 6),
        ]
    if p.shape[1] == 2:
        clicked = y[:, 0] == 1
        a = y[clicked, 1]
        b = p[clicked, 1] / p[clicked, 0].clip(1e-12)
        out["cvr"] = [round(roc_auc_score(a, b), 6), round(log_loss(a, b), 6)]
    return out


def run(df, fields, output, features=None, epochs=5, seed=17):
    torch.set_num_threads(2)
    (x, h, y), splits, vocab, frame = prepare(df, fields)
    train, val, test = map(torch.from_numpy, splits)
    result = {
        "seed": seed,
        "epochs": epochs,
        "counts": [[len(i), *y[i].sum(0).int().tolist()] for i in splits],
        "test_with_history": int(h[test].any(1).sum()),
        "models": {},
    }
    print(result, flush=True)
    variants = (
        ["deepfm", "mean", "din", "esmm", "ple"]
        if features is None
        else ["ple", "ple_clip"]
    )
    for name in variants:
        torch.manual_seed(seed)
        rng = torch.Generator().manual_seed(seed)
        table = torch.empty(1, 0)
        keys = torch.zeros(len(x), dtype=torch.long)
        if name == "ple_clip":
            table = torch.as_tensor(features, dtype=torch.float32)
            keys = torch.as_tensor(frame.campaign.to_numpy(), dtype=torch.long)
        model = Ranker(name.split("_")[0], vocab, len(fields), table.shape[1])
        opt = torch.optim.Adam(model.parameters(), lr=0.003)
        loss = torch.nn.BCELoss()

        def predict(i):
            return model(x[i], h[i], table[keys[i]])

        @torch.no_grad()
        def infer(ids):
            return torch.cat([predict(i) for i in ids.split(2048)])

        best = float("inf")
        for epoch in range(1, epochs + 1):
            model.train()
            for i in train[torch.randperm(len(train), generator=rng)].split(1024):
                p = predict(i)
                l = loss(p, y[i, : p.shape[1]])
                opt.zero_grad()
                l.backward()
                opt.step()
            model.eval()
            p = infer(val)
            score = loss(p, y[val, : p.shape[1]]).item()
            if score < best:
                best = score
                chosen = epoch
                state = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(state)
        pred = infer(test).numpy()
        metrics = evaluate(y[test].numpy(), pred)
        active = h[test].any(1).numpy()
        if features is None and len(np.unique(y[test].numpy()[active, 0])) == 2:
            metrics["history_ctr"] = evaluate(
                y[test].numpy()[active], pred[active, :1]
            )["ctr"]
        result["models"][name] = dict(epoch=chosen, **metrics)
        print(name, chosen, metrics, flush=True)
        Path(output).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--rows", type=int, default=200000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--output", default="criteo.json")
    args = parser.parse_args()
    df = pd.read_csv(
        args.path,
        sep="\t",
        nrows=args.rows,
        usecols=FIELDS + ["uid", "timestamp", "click", "conversion"],
    )
    if len(df) != args.rows:
        raise ValueError("Incomplete input")
    run(df, FIELDS, args.output, epochs=args.epochs)
