"""Offline metrics and retrieval ablations."""

from collections import defaultdict
from math import log2
from random import Random

from .data import timeline
from .recommend import Recommender, WEIGHT_GRID
from .search import SearchIndex, title_tokens


def rank_metrics(items, relevant, k):
    hits = [int(item in relevant) for item in items[:k]]
    dcg = sum(hit / log2(rank + 2) for rank, hit in enumerate(hits))
    ideal = sum(1 / log2(rank + 2) for rank in range(min(k, len(relevant))))
    first = next((1 / (rank + 1) for rank, hit in enumerate(hits) if hit), 0.0)
    return sum(hits) / len(relevant), dcg / ideal, first


def search_cases(movies, seed=42, size=100):
    by_title = defaultdict(set)
    for movie in movies.values():
        by_title[title_tokens(movie.title)].add(movie.id)

    pools = {"exact": [], "partial": [], "typo": []}
    for words, relevant in sorted(by_title.items()):
        if not words:
            continue
        pools["exact"].append((" ".join(words), relevant))
        if len(words) >= 3:
            pools["partial"].append((" ".join(words[:-1]), relevant))
        index = max(range(len(words)), key=lambda i: len(words[i]))
        longest = words[index]
        offset = next((j for j in range(1, len(longest) - 2)
                       if longest[j] != longest[j + 1]), None)
        if len(longest) >= 5 and offset is not None:
            changed = longest[:offset] + longest[offset:offset + 2][::-1] + longest[offset + 2:]
            query = " ".join((*words[:index], changed, *words[index + 1:]))
            pools["typo"].append((query, relevant))
    rng = Random(seed)
    cases = {}
    for kind, pool in pools.items():
        labels = defaultdict(set)
        for query, relevant in pool:
            labels[query].update(relevant)
        cases[kind] = rng.sample(sorted(labels.items()), min(size, len(labels)))
    return cases


def evaluate_search(movies, k):
    index = SearchIndex(movies)
    cases = search_cases(movies)
    scores = {}
    for method in ("bm25", "hybrid", "rerank"):
        scores[method] = {}
        for kind, examples in cases.items():
            if not examples:
                continue
            sums = [0.0] * 4
            for query, relevant in examples:
                result = index.search(query, k, method)
                values = (*rank_metrics(result.items, relevant, k),
                          len(result.candidates & relevant) / len(relevant))
                sums = [total + value for total, value in zip(sums, values)]
            scores[method][kind] = dict(zip(
                ("recall", "ndcg", "mrr", "pool_recall"),
                (value / len(examples) for value in sums),
            ))
    return {"cases": {kind: len(rows) for kind, rows in cases.items()}, "methods": scores}


def recommendation_cases(model, future):
    expected = defaultdict(set)
    cold_items = 0
    for row in future:
        if row.value < 4 or row.item in model.seen.get(row.user, ()):
            continue
        if row.item not in model.catalog:
            cold_items += 1
            continue
        expected[row.user].add(row.item)
    return {user: (model.candidates(user), relevant) for user, relevant in sorted(expected.items())}, cold_items


def rec_scores(model, cases, k, method, weights=None):
    groups = defaultdict(list)
    returned = set()
    for user, (lanes, relevant) in cases.items():
        ranking = model.rank(lanes, k, method, weights) if weights else model.rank(lanes, k, method)
        returned.update(ranking)
        scores = rank_metrics(ranking, relevant, k)
        group = "warm" if user in model.seen else "cold"
        groups[group].append(scores)
        groups["all"].append(scores)

    result = {}
    for group, measures in groups.items():
        result[group] = {"users": len(measures), **dict(zip(
            ("recall", "ndcg", "mrr"), (sum(column) / len(measures) for column in zip(*measures)),
        ))}
    result["catalog_coverage"] = len(returned) / max(1, len(model.catalog))
    return result


def evaluate_recommendation(movies, ratings, k):
    early, validation, test, cutoffs = timeline(ratings)
    validation_model = Recommender(movies, early)
    validation_cases, _ = recommendation_cases(validation_model, validation)
    if not validation_cases:
        raise ValueError("no valid recommendation examples in validation")
    weights = max(WEIGHT_GRID, key=lambda w: rec_scores(
        validation_model, validation_cases, k, "hybrid", w,
    )["all"]["ndcg"])
    final = Recommender(movies, early + validation)
    test_cases, excluded = recommendation_cases(final, test)
    if not test_cases:
        raise ValueError("no valid recommendation examples in test")
    return {
        "event_counts": [len(early), len(validation), len(test)],
        "cutoffs": list(cutoffs),
        "excluded_cold_item_positives": excluded,
        "candidate_sizes": [100, 100, 100],
        "hybrid_weights": weights,
        "methods": {m: rec_scores(final, test_cases, k, m, weights)
                    for m in ("popular", "itemcf", "hybrid")},
    }
