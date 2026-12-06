"""Explore and benchmark the two retrieval flows."""

import argparse
import json
from pathlib import Path

from .data import fingerprint, read_movies, read_ratings
from .evaluate import evaluate_recommendation, evaluate_search
from .recommend import Recommender
from .search import SearchIndex
from .service import recommend_rows, search_rows, serve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="MovieLens ZIP or CSV directory")
    parser.add_argument("-k", type=int, default=10)
    sub = parser.add_subparsers(dest="command", required=True)
    search = sub.add_parser("search")
    search.add_argument("query")
    search.add_argument("--method", choices=("bm25", "hybrid", "rerank"), default="rerank")
    rec = sub.add_parser("recommend")
    rec.add_argument("user", type=int)
    rec.add_argument("--method", choices=("popular", "itemcf", "hybrid"), default="hybrid")
    server = sub.add_parser("serve")
    server.add_argument("--port", type=int, default=8000)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--output", type=Path, help="write report to a new JSON file")
    args = parser.parse_args()
    if not 1 <= args.k <= 50:
        parser.error("-k must be between 1 and 50")

    movies = read_movies(args.data)
    if args.command == "serve":
        if not 0 <= args.port <= 65535:
            parser.error("port must be between 0 and 65535")
        serve(movies, read_ratings(args.data), args.port)
        return
    if args.command == "search":
        rows = search_rows(movies, SearchIndex(movies), args.query, args.k, args.method)
    elif args.command == "recommend":
        model = Recommender(movies, read_ratings(args.data))
        rows = recommend_rows(movies, model, args.user, args.k, args.method)
    else:
        ratings = read_ratings(args.data)
        report = {
            "k": args.k,
            "movies": len(movies),
            "ratings": len(ratings),
            "source_sha256": fingerprint(args.data),
            "search": evaluate_search(movies, args.k),
            "recommendation": evaluate_recommendation(movies, ratings, args.k),
        }
        payload = json.dumps(report, ensure_ascii=False, indent=2)
        if args.output is not None:
            with args.output.open("x", encoding="utf-8") as handle:
                handle.write(payload + "\n")
        print(payload)
        return
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
