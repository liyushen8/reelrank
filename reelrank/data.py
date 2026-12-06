"""Read MovieLens from an archive or a directory containing the two CSVs."""

import csv
import hashlib
import io
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile


@dataclass(frozen=True)
class Movie:
    id: int
    title: str
    genres: tuple[str, ...]


@dataclass(frozen=True)
class Rating:
    user: int
    item: int
    value: float
    at: int


@contextmanager
def csv_file(source, name):
    if source.is_dir():
        with (source / name).open(encoding="utf-8-sig", newline="") as handle:
            yield handle
    else:
        with ZipFile(source) as archive:
            matching = [member for member in archive.namelist() if Path(member).name == name]
            if len(matching) != 1:
                raise ValueError(f"archive must contain exactly one {name}")
            with archive.open(matching[0]) as raw:
                with io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as handle:
                    yield handle


def read_movies(source):
    with csv_file(source, "movies.csv") as handle:
        result = {}
        for row in csv.DictReader(handle):
            item = int(row["movieId"])
            genres = tuple(genre for genre in row["genres"].split("|") if genre != "(no genres listed)")
            result[item] = Movie(item, row["title"], genres)
    return result


def read_ratings(source):
    with csv_file(source, "ratings.csv") as handle:
        return [
            Rating(int(row["userId"]), int(row["movieId"]), float(row["rating"]), int(row["timestamp"]))
            for row in csv.DictReader(handle)
        ]


def fingerprint(source):
    hashes = {}
    for name in ("movies.csv", "ratings.csv"):
        with csv_file(source, name) as handle:
            normalized = handle.read().replace("\r\n", "\n")
        hashes[name] = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return hashes


def timeline(ratings):
    if len(ratings) < 20:
        raise ValueError("at least 20 ratings are required for the temporal benchmark")
    times = sorted(row.at for row in ratings)
    validation_start, test_start = times[int(len(times) * .70)], times[int(len(times) * .85)]
    if validation_start == test_start:
        raise ValueError("not enough distinct timestamps for validation and test")
    train = [row for row in ratings if row.at < validation_start]
    validation = [row for row in ratings if validation_start <= row.at < test_start]
    test = [row for row in ratings if row.at >= test_start]
    return train, validation, test, (validation_start, test_start)
