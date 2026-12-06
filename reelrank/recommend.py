"""Multi-channel recommendations from pre-cutoff ratings only."""

from collections import Counter, defaultdict
from itertools import combinations
from math import sqrt

from .search import rank_fusion, top


WEIGHTS = (1.0, .15, .10)
WEIGHT_GRID = tuple((1., genre, pop) for genre in (0., .15, .3) for pop in (.1, .25, .5))


class Recommender:
    def __init__(self, movies, ratings):
        self.movies = movies
        histories = defaultdict(list)
        for rating in sorted(ratings, key=lambda row: (row.at, row.user, row.item)):
            histories[rating.user].append(rating)
        self.seen = {user: {row.item for row in rows} for user, rows in histories.items()}
        self.likes = {user: list(dict.fromkeys(row.item for row in reversed(rows) if row.value >= 4))
                      for user, rows in histories.items()}
        self.catalog = {row.item for row in ratings} & movies.keys()
        popularity = Counter(item for items in self.likes.values() for item in items)
        self.popular = sorted(self.catalog, key=lambda item: (-popularity[item], item))
        self.genre_lists = defaultdict(list)
        for item in self.popular:
            for genre in movies[item].genres:
                self.genre_lists[genre].append(item)

        counts = Counter()
        pairs = defaultdict(Counter)
        for liked in self.likes.values():
            recent = liked[:80]
            counts.update(recent)
            for a, b in combinations(recent, 2):
                pairs[a][b] += 1
                pairs[b][a] += 1
        self.neighbors = {}
        for item, related in pairs.items():
            scores = {other: co / (sqrt(counts[item] * counts[other]) + 8)
                      for other, co in related.items() if co >= 2}
            self.neighbors[item] = [(other, scores[other]) for other in top(scores, 60)]

    def candidates(self, user, limit=100):
        seen = self.seen.get(user, set())
        history = self.likes.get(user, [])[:30]
        cf = defaultdict(float)
        genres = Counter()
        for index, item in enumerate(history):
            weight = 1 / (1 + .06 * index)
            for neighbor, similarity in self.neighbors.get(item, ()):
                if neighbor not in seen and neighbor in self.catalog:
                    cf[neighbor] += weight * similarity
            movie = self.movies.get(item)
            if movie is not None:
                for genre in movie.genres:
                    genres[genre] += weight

        content = defaultdict(float)
        for genre in top(genres, 4):
            for rank, item in enumerate(self.genre_lists[genre][:300], 1):
                if item not in seen:
                    content[item] += genres[genre] / (20 + rank)
        popular = [item for item in self.popular if item not in seen][:limit]
        return top(cf, limit), top(content, limit), popular

    @staticmethod
    def rank(lanes, k, method, weights=WEIGHTS):
        cf, genre, popular = lanes
        if method == "popular":
            return popular[:k]
        if method == "itemcf":
            return list(dict.fromkeys(cf + popular))[:k]
        if method == "hybrid":
            return top(rank_fusion((cf, genre, popular), weights), k)
        raise ValueError("unknown recommendation method")
