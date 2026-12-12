"""Deterministic synthetic smoke data only."""
import csv
from datetime import datetime, timedelta
from random import Random


def generate(path):
    rng = Random(42)
    with open(path, "w", newline="", encoding="utf8") as f:
        out = csv.writer(f)
        out.writerow("srch_id date_time prop_id price_usd prop_starrating prop_review_score prop_location_score1 promotion_flag visitor_hist_adr_usd srch_children_count srch_length_of_stay click_bool booking_bool".split())
        for q in range(300):
            budget = rng.choice([70, 130, 250])
            kids, nights = rng.randrange(3), rng.randint(1, 8)
            rows, scores = [], []
            for item in rng.sample(range(100), 24):
                stars = 2+item%4
                price = rng.randint(15, 65)*stars
                review, loc, promo = rng.randint(20,50)/10, rng.random()*5, rng.randrange(2)
                scores.append(review+.2*loc+promo-abs(price-budget)/budget+rng.gauss(0,1))
                rows.append([q, datetime(2024,1,1)+timedelta(hours=q), item, price, stars,
                             review, loc, promo, budget, kids, nights])
            best = sorted(range(len(rows)), key=scores.__getitem__, reverse=True)
            for i, row in enumerate(rows):
                out.writerow(row+[int(i in best[:2]), int(i==best[0] and q%3==0)])


if __name__ == "__main__":
    generate("synthetic.csv")
