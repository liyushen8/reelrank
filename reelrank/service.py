"""Read-only search and recommendation service."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from .recommend import Recommender
from .search import SearchIndex


def search_rows(movies, index, query, k, method):
    hits = index.search(query, k, method)
    return [{"id": item, "title": movies[item].title, "sources": hits.sources[item]}
            for item in hits.items]


def recommend_rows(movies, model, user, k, method):
    lanes = model.candidates(user)
    labels = ("itemcf", "genre", "popular")
    return [{"id": item, "title": movies[item].title,
             "sources": [name for name, lane in zip(labels, lanes, strict=True) if item in lane]}
            for item in model.rank(lanes, k, method)]


class CatalogService:
    def __init__(self, movies, ratings):
        self.movies = movies
        self.index = SearchIndex(movies)
        self.recommender = Recommender(movies, ratings)

    def dispatch(self, target):
        url = urlsplit(target)
        if url.path == "/health":
            return 200, {"status": "ok"}
        if url.path not in {"/search", "/recommend"}:
            return 404, {"error": "unknown endpoint"}
        query = parse_qs(url.query, keep_blank_values=True, max_num_fields=5)
        if any(len(values) != 1 for values in query.values()):
            raise ValueError("parameters must only appear once")
        params = {key: values[0] for key, values in query.items()}
        k = int(params.get("k", 10))
        if not 1 <= k <= 50:
            raise ValueError("k must be between 1 and 50")

        if url.path == "/search":
            text = params.get("q", "").strip()
            if not 1 <= len(text) <= 200:
                raise ValueError("q must contain 1 to 200 characters")
            items = search_rows(self.movies, self.index, text, k, params.get("method", "rerank"))
        else:
            user = int(params.get("user", 0))
            if user < 1:
                raise ValueError("user must be a positive integer")
            items = recommend_rows(
                self.movies, self.recommender, user, k, params.get("method", "hybrid"),
            )
        return 200, {"items": items}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            status, payload = self.server.catalog.dispatch(self.path)
        except ValueError as error:
            status, payload = 400, {"error": str(error)}
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def serve(movies, ratings, port):
    catalog = CatalogService(movies, ratings)
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        server.catalog = catalog
        print(f"ReelRank is listening at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return
