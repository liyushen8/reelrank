"""Query-level pairwise logistic ranker. Rows are in baseline order."""
import json
import numpy as np


def fit(groups, decay):
    pairs = []
    rng = np.random.default_rng(17)
    for x, y, *_ in groups:
        i, j = np.where(y[:, None] > y)
        if not i.size:
            continue
        # Sample by gain gap, giving each informative request equal weight.
        gap = 2.0**y[i] - 2.0**y[j]
        k = rng.choice(i.size, 32, p=gap/gap.sum())
        pairs.append(x[i[k]] - x[j[k]])
    if not pairs:
        raise ValueError("No training request has different relevance grades")
    d = np.vstack(pairs)
    w = np.zeros(d.shape[1])
    for _ in range(120):
        z = np.clip(d @ w, -40, 40)
        w += .4 * ((1 / (1 + np.exp(z))) @ d / len(d) - decay*w)
    return w


def dcg(y):
    return ((2.0**y[:10]-1) / np.log2(np.arange(len(y[:10]))+2)).sum()


def diversify(order, tags, penalty):
    # Penalize repeat categories in units of rank positions.
    remaining = list(order)
    ranks = {i: r for r, i in enumerate(order)}
    counts = {}
    chosen = []
    while remaining and len(chosen) < 10:
        i = min(remaining, key=lambda j: ranks[j]+penalty*counts.get(tags[j], 0))
        chosen.append(i)
        counts[tags[i]] = counts.get(tags[i], 0)+1
        remaining.remove(i)
    return chosen


def tree_scores(model, groups):
    predictions = model.predict(np.vstack([g[0] for g in groups]), num_threads=2)
    return np.split(predictions, np.cumsum([len(g[1]) for g in groups])[:-1])


def train_tree(train, valid):
    import lightgbm as lgb

    def dataset(groups, reference=None):
        return lgb.Dataset(np.vstack([g[0] for g in groups]),
                           label=np.concatenate([g[1] for g in groups]),
                           group=[len(g[1]) for g in groups], reference=reference)

    data = dataset(train)
    params = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[10],
                  learning_rate=.05, num_leaves=15, min_data_in_leaf=30,
                  lambda_l2=1., seed=17, deterministic=True, force_col_wise=True,
                  num_threads=2, verbosity=-1)
    return lgb.train(params, data, num_boost_round=200,
                     valid_sets=[dataset(valid, data)],
                     callbacks=[lgb.early_stopping(20, verbose=False)])


def evaluate(groups, weights=None, penalty=0, scores=None):
    rows = []
    for i, (x, y, ideal, tags) in enumerate(groups):
        values = scores[i] if scores is not None else (x @ weights if weights is not None else None)
        order = np.arange(len(y)) if values is None else np.argsort(-values, kind="stable")
        chosen = diversify(order, tags, penalty)
        rows.append([dcg(y[chosen])/dcg(ideal), float(y[chosen].max() == ideal[0]),
                     len({tags[i] for i in chosen})])
    return dict(zip(("ndcg10", "top_grade_hit10", "distinct_groups10"),
                    np.mean(rows, axis=0).tolist()))


def experiment(train, valid, test):
    if not all((train, valid, test)):
        raise ValueError("Need labeled requests in every time split")
    trials = [(l, fit(train, l)) for l in (.001, .01, .1)]
    l, w = max(trials, key=lambda t: evaluate(valid, t[1])["ndcg10"])
    tree = train_tree(train, valid)
    scores = tree_scores(tree, test)
    return dict(lambdarank=evaluate(test, scores=scores),
                lambdarank_diversified=evaluate(test, penalty=2, scores=scores),
                best_iteration=tree.best_iteration,
                gain=tree.feature_importance(importance_type="gain").tolist(),
                requests=list(map(len, (train, valid, test))), l2=l, weights=w.tolist(),
                baseline=evaluate(test), learned=evaluate(test, w), diversified=evaluate(test, w, 2)), tree


def movies():
    from pathlib import Path
    from collections import defaultdict
    from reelrank.data import read_movies, read_ratings
    from reelrank.recommend import Recommender
    path = Path("data/ml-latest-small")
    catalog = read_movies(path)
    rows = sorted(read_ratings(path), key=lambda r: r.at)
    cuts = [rows[len(rows)*i//10].at for i in range(3, 10)] + [rows[-1].at+1]
    folds = []
    for start, end in zip(cuts, cuts[1:]):
        model = Recommender(catalog, [r for r in rows if r.at < start])
        targets = defaultdict(set)
        for r in rows:
            if start <= r.at < end and r.value >= 4 and r.user in model.seen:
                targets[r.user].add(r.item)
        fold = []
        for user, target in targets.items():
            lanes = model.candidates(user)
            ids = model.rank(lanes, 100, "hybrid")
            ranks = [{a: 20/(21+j) for j, a in enumerate(lane)} for lane in lanes]
            x = np.array([[rank.get(a, 0) for rank in ranks] for a in ids])
            y = np.array([int(a in target) for a in ids])
            fold.append((x, y, np.ones(len(target)), [catalog[a].genres[:1] for a in ids]))
        folds.append(fold)
    test = folds[-2]+folds[-1]
    result, _ = experiment(sum(folds[:4], []), folds[4], test)
    result.update(cuts=cuts, recall100=float(np.mean([y.sum()/len(t) for _,y,t,_ in test])))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    movies()
