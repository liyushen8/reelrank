import unittest

from reelrank.data import Movie, Rating, timeline
from reelrank.evaluate import rank_metrics, recommendation_cases, search_cases
from reelrank.recommend import Recommender
from reelrank.search import SearchIndex, title_tokens
from reelrank.service import CatalogService


class ReelRankTests(unittest.TestCase):
    def setUp(self):
        self.movies = {
            1: Movie(1, "Matrix, The (1999)", ("Sci-Fi",)),
            2: Movie(2, "Interstellar (2014)", ("Sci-Fi",)),
            3: Movie(3, "Toy Story (1995)", ("Animation",)),
            4: Movie(4, "Toy Story (2025)", ("Animation",)),
        }
        self.ratings = [Rating(user, item, 4, user * 10 + item)
                        for user, items in ((1, (1,)), (2, (1, 2)), (3, (1, 2, 3)))
                        for item in items]

    def test_title_normalization_and_year(self):
        self.assertEqual(title_tokens(self.movies[1].title), ("the", "matrix"))
        index = SearchIndex(self.movies)
        self.assertEqual(index.search("Toy Story (2025)", method="rerank").items[0], 4)
        self.assertEqual(index.search("!!!").items, [])

    def test_trigram_recovers_typo(self):
        index = SearchIndex(self.movies)
        self.assertNotIn(2, index.search("interstelalr", method="bm25").candidates)
        self.assertEqual(index.search("interstelalr", method="rerank").items[0], 2)

    def test_positive_labels_group_movie_editions(self):
        case = dict(search_cases(self.movies)["exact"])
        self.assertEqual(case["toy story"], {3, 4})

    def test_train_filter_cold_fallback_and_evidence(self):
        model = Recommender(self.movies, self.ratings)
        lanes = model.candidates(1)
        self.assertIn(2, lanes[0])
        output = model.rank(lanes, 10, "hybrid")
        self.assertNotIn(1, output)
        self.assertNotIn(4, output)
        self.assertEqual(model.rank(model.candidates(99), 10, "hybrid"), model.popular)
        cases, cold = recommendation_cases(model, [Rating(1, 4, 5, 100), Rating(1, 2, 5, 100)])
        self.assertEqual(cases[1][1], {2})
        self.assertEqual(cold, 1)

    def test_repeat_timestamp_stays_together(self):
        rows = [Rating(1, n, 4, n // 2) for n in range(60)]
        train, valid, test, _ = timeline(rows)
        self.assertLess(max(r.at for r in train), min(r.at for r in valid))
        self.assertLess(max(r.at for r in valid), min(r.at for r in test))
        self.assertEqual(len(train) + len(valid) + len(test), len(rows))

    def test_rank_metrics_and_api(self):
        self.assertEqual(rank_metrics([2, 1], {1}, 2)[2], .5)
        service = CatalogService(self.movies, self.ratings)
        self.assertEqual(service.dispatch("/search?q=Matrix&k=1")[1]["items"][0]["id"], 1)
        self.assertEqual(service.dispatch("/recommend?user=1&k=1")[0], 200)
        self.assertEqual(service.dispatch("/missing")[0], 404)
        with self.assertRaises(ValueError):
            service.dispatch("/search?q=test&k=0")


if __name__ == "__main__":
    unittest.main()
