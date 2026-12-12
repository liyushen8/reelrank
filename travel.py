"""Time-ordered Expedia event replay. Item IDs denote classes, not hotels."""
import csv
import json
import sys
from collections import Counter, defaultdict
from itertools import islice
import numpy as np
from ranker import experiment, evaluate


def prepare(path, limit=25000, observer=None):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = sorted(islice(csv.DictReader(f), limit), key=lambda r: r["timestamp"])
    if len(rows) < limit:
        raise ValueError("Insufficient input rows")
    cuts = [rows[len(rows)*i//10]["timestamp"] for i in (4, 6, 7, 8)]
    groups = [[], [], []]
    counts = defaultdict(Counter)
    repeats = {(r["user_id"], r["ctx_dest_id"], r["item_id"])
               for r in rows if r["timestamp"] < cuts[0]}
    global_test = []
    dropped = 0
    for start, end in zip(cuts, cuts[1:]+[None]):
        counts.clear()
        for r in rows:
            if r["timestamp"] >= start:
                break
            for k in keys(r):
                counts[k][r["item_id"]] += 1
        popular = counts[()].most_common()
        global_rank = {a: i for i, (a, _) in enumerate(popular)}
        for r in rows:
            if r["timestamp"] < start or (end and r["timestamp"] >= end):
                continue
            identity = (r["user_id"], r["ctx_dest_id"], r["item_id"])
            if identity in repeats:
                dropped += 1
                continue
            repeats.add(identity)
            lanes = [counts[k] for k in keys(r)]
            local = lanes[1]
            ids = sorted(global_rank, key=lambda a: (-local[a], global_rank[a]))[:20]
            features = [[c[a]/max(1, c.total()) for a in ids] for c in lanes]
            y = np.array([int(i == r["item_id"]) for i in ids])
            if start == cuts[-1]:
                labels = np.array([int(i == r["item_id"]) for i in global_rank][:20])
                global_test.append((None, labels, np.ones(1), list(global_rank)[:20]))
            split = max(0, cuts.index(start)-1)
            groups[split].append((np.array(features).T, y, np.ones(1), ids))
            if observer is not None:
                observer(split, r, ids)
    return groups, global_test, cuts, dropped


def replay(path, limit=25000):
    groups, global_test, cuts, dropped = prepare(path, limit)
    result, _ = experiment(*groups)
    test = groups[-1]
    for name in ("diversified", "lambdarank_diversified"):
        del result[name]
    result["global_popularity"] = evaluate(global_test)
    for name in ("global_popularity", "baseline", "learned", "lambdarank"):
        del result[name]["distinct_groups10"]
    result.update(events=limit, cutoffs=cuts, excluded_repeat=dropped,
                  features=["global", "destination", "party", "package", "destination_party", "country"],
                  recall20=float(np.mean([y.sum() for _, y, *_ in test])))
    return result


def keys(r):
    d, p = r["ctx_dest_id"], r["ctx_party_type"]
    return [(), ("dest", d), ("party", p), ("package", r["ctx_is_package"]),
            ("both", d, p), ("country", r["ctx_user_country"])]


if __name__ == "__main__":
    print(json.dumps(replay(sys.argv[1]), indent=2))
