
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "ml-100k"

RATING_COLUMNS = [
    "user_id",
    "movie_id",
    "rating",
    "timestamp"
]

MOVIE_COLUMNS = [
    "movie_id",
    "title",
    "release_date",
    "video_release_date",
    "IMDb_URL",
    "unknown",
    "Action",
    "Adventure",
    "Animation",
    "Children",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western"
]

GENRE_COLUMNS = MOVIE_COLUMNS[5:]


class MovieLensDataLoader:

    def __init__(self, ratings_path=None, movies_path=None):

        self.ratings_path = (
            Path(ratings_path)
            if ratings_path is not None
            else DATA_DIR / "u.data"
        )

        self.movies_path = (
            Path(movies_path)
            if movies_path is not None
            else DATA_DIR / "u.item"
        )

    def load_ratings(self):

        if not self.ratings_path.exists():
            raise FileNotFoundError(
                f"Ratings file not found: {self.ratings_path}"
            )

        ratings = pd.read_csv(
            self.ratings_path,
            sep="\t",
            names=RATING_COLUMNS,
            header=None
        )

        ratings["user_id"] = ratings["user_id"].astype(int)
        ratings["movie_id"] = ratings["movie_id"].astype(int)
        ratings["rating"] = ratings["rating"].astype(float)

        return ratings

    def load_movies(self):

        if not self.movies_path.exists():
            raise FileNotFoundError(
                f"Movies file not found: {self.movies_path}"
            )

        movies = pd.read_csv(
            self.movies_path,
            sep="|",
            encoding="latin-1",
            names=MOVIE_COLUMNS,
            header=None
        )

        movies["movie_id"] = movies["movie_id"].astype(int)

        movies["genres"] = movies[GENRE_COLUMNS].apply(
            lambda row: " ".join(
                genre
                for genre in GENRE_COLUMNS
                if row[genre] == 1
            ),
            axis=1
        )

        return movies

    def load_data(self):

        ratings = self.load_ratings()
        movies = self.load_movies()

        return ratings, movies
