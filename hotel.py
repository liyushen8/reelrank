"""Expedia-style logged slate replay. Input sorted/grouped by srch_id."""
import argparse
import csv
import json
from itertools import groupby, islice
import numpy as np
from ranker import experiment, diversify

FEATURES = ["review", "stars", "location", "promotion", "price_advantage",
            "history_match", "family_stars", "long_stay_savings", "missing_review"]


def number(row, key, default=0):
    try:
        v = float(row.get(key, ""))
        return v if np.isfinite(v) else default
    except (ValueError, TypeError):
        return default


def features(rows):
    prices = [number(r, "price_usd") for r in rows]
    median = np.median([p for p in prices if p > 0] or [1])
    result = []
    for r, price in zip(rows, prices):
        price = price if price > 0 else median
        stars = number(r, "prop_starrating")/5
        review = number(r, "prop_review_score", -1)
        cheap = (median-price)/(median+price)
        history = number(r, "visitor_hist_adr_usd")
        match = min(price, history)/max(price, history) if history > 0 else 0
        result.append([review/5 if review >= 0 else .6, stars,
                       np.tanh(number(r, "prop_location_score1")/3),
                       number(r, "promotion_flag"), cheap, match,
                       stars*(number(r, "srch_children_count") > 0),
                       cheap*min(number(r, "srch_length_of_stay"), 7)/7, int(review < 0)])
    return np.array(result)


def slate(rows):
    if len({r["prop_id"] for r in rows}) != len(rows):
        raise ValueError("Repeated property in search")
    x = features(rows)
    # Review + location + price baseline. Never use logged display position.
    order = np.argsort(-(x[:, 0]+.4*x[:, 2]+.3*x[:, 4]), kind="stable")
    y = np.array([5 if int(r["booking_bool"]) else int(r["click_bool"]) for r in rows])
    tags = [int(number(rows[i], "prop_starrating")) for i in order]
    return x[order], y[order], np.sort(y)[::-1], tags, order


def replay(source, limit):
    seen, groups = set(), []
    with open(source, encoding="utf-8-sig", newline="") as f:
        requests = groupby(csv.DictReader(f), key=lambda r: r["srch_id"])
        for key, part in islice(requests, limit):
            if key in seen:
                raise ValueError("Group input by srch_id first")
            seen.add(key)
            rows = sorted(part, key=lambda r: r["prop_id"])
            if len({r["date_time"] for r in rows}) != 1:
                raise ValueError("Inconsistent request timestamp")
            group = slate(rows)
            if group[2][0]:
                groups.append((rows[0]["date_time"], group, rows))
    groups.sort(key=lambda g: g[0])
    if len(groups) < 10:
        raise ValueError("Need at least 10 requests with clicks or bookings")
    a, b = [groups[int(len(groups)*q)][0] for q in (.7, .85)]
    splits = [[], [], []]
    for t, g, _ in groups:
        splits[int(t >= a)+int(t >= b)].append(g[:4])
    result, tree = experiment(*splits)
    _, (x, _, _, tags, order), rows = groups[-1]
    indices = diversify(np.argsort(-tree.predict(x, num_threads=2), kind="stable"), tags, 2)
    result.update(source=str(source), features=FEATURES, cutoffs=[a,b],
                  dropped_no_action=len(seen)-len(groups), example_query=rows[0]["srch_id"],
                  example_top10=[rows[order[i]]["prop_id"] for i in indices])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("--limit", type=int, default=10000)
    args = parser.parse_args()
    print(json.dumps(replay(args.csv, args.limit), indent=2))
