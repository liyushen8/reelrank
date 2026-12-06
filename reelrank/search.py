"""BM25 and character n-gram retrieval with reciprocal rank fusion."""

import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from heapq import nsmallest

YEAR = re.compile(r"\s*\((\d{4})\)\s*$")
ARTICLE = re.compile(r"^(.*),\s*(the|a|an)$", flags=re.IGNORECASE)


def tokens(text):
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(char for char in text if not unicodedata.combining(char))
    return tuple(re.findall(r"[^\W_]+", text))


def title_tokens(title):
    title = YEAR.sub("", title)
    return tokens(ARTICLE.sub(r"\2 \1", title))


def grams(words):
    return {padded[start:start + 3] for word in words for padded in ("^" + word + "$",)
            for start in range(len(padded) - 2)}


def top(scores, limit):
    return nsmallest(limit, scores, key=lambda item: (-scores[item], item))


def rank_fusion(lanes, weights=None, offset=20):
    scores = defaultdict(float)
    weights = weights if weights is not None else (1.0,) * len(lanes)
    for lane, weight in zip(lanes, weights, strict=True):
        if weight:
            for rank, item in enumerate(lane, 1):
                scores[item] += weight / (offset + rank)
    return scores


@dataclass
class SearchResult:
    items: list[int]
    candidates: set[int]
    sources: dict[int, tuple[str, ...]]


class SearchIndex:
    def __init__(self, movies):
        self.words = {}
        self.years = {}
        self.char_counts = {}
        self.term_postings = defaultdict(dict)
        self.char_postings = defaultdict(list)
        for item, movie in movies.items():
            words = title_tokens(movie.title)
            self.words[item] = words
            match = YEAR.search(movie.title)
            self.years[item] = match[1] if match else None
            for term, frequency in Counter(words).items():
                self.term_postings[term][item] = frequency
            features = grams(words)
            self.char_counts[item] = len(features)
            for feature in features:
                self.char_postings[feature].append(item)
        self.average_length = sum(map(len, self.words.values())) / max(1, len(movies)) or 1

    def lexical(self, words):
        scores = defaultdict(float)
        for term in sorted(set(words)):
            hits = self.term_postings.get(term, {})
            idf = math.log1p((len(self.words) - len(hits) + .5) / (len(hits) + .5))
            for item, count in hits.items():
                length = len(self.words[item]) / self.average_length
                scores[item] += idf * count * 2.2 / (count + 1.2 * (.25 + .75 * length))
        return scores

    def fuzzy(self, words):
        features = grams(words)
        matches = Counter(item for feature in features for item in self.char_postings.get(feature, ()))
        return {item: 2 * count / (len(features) + self.char_counts[item])
                for item, count in matches.items()}

    def search(self, query, k=10, method="hybrid", candidate_limit=60):
        match = YEAR.search(query)
        year = match[1] if match else None
        words = title_tokens(query)
        if method not in {"bm25", "hybrid", "rerank"} or not 1 <= k <= candidate_limit:
            raise ValueError("invalid search mode or candidate budget")
        if not words:
            return SearchResult([], set(), {})
        lexical = top(self.lexical(words), candidate_limit)
        fuzzy_scores = self.fuzzy(words) if method != "bm25" else {}
        fuzzy = top(fuzzy_scores, candidate_limit)
        scores = rank_fusion((lexical, fuzzy))
        if method == "rerank":
            for item in scores:
                scores[item] += .14 * (self.words[item] == words)
                scores[item] += .045 * fuzzy_scores.get(item, 0)
                if year:
                    scores[item] *= 1.6 if self.years[item] == year else .5
        candidates = set(scores)
        items = top(scores, k)
        lexical, fuzzy = set(lexical), set(fuzzy)
        sources = {item: tuple(name for name, lane in (("bm25", lexical), ("trigram", fuzzy))
                               if item in lane) for item in items}
        return SearchResult(items, candidates, sources)
