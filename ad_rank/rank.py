"""Illustrative bidding on a common request with hypothetical pay-per-conversion bids."""

import numpy as np


def rank(probabilities, bids):
    p = np.asarray(probabilities, dtype=float)
    bids = np.asarray(bids, dtype=float)
    if p.shape != (len(bids), 2) or bids.ndim != 1:
        raise ValueError("Expected [CTR, joint] per bid")
    if not (
        np.isfinite(p).all()
        and np.isfinite(bids).all()
        and (bids >= 0).all()
        and (p[:, 0] <= 1).all()
        and (p[:, 1] >= 0).all()
        and (p[:, 1] <= p[:, 0]).all()
    ):
        raise ValueError("Invalid funnel probabilities or bids")
    scores = 1000 * p[:, 1] * bids
    return [(int(i), float(scores[i])) for i in np.argsort(-scores, kind="stable")]


if __name__ == "__main__":
    print(rank([[0.12, 0.006], [0.06, 0.012]], [20, 15]))
