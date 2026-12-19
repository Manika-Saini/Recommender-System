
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
    "movie_id", "title", "release_date", "video_release_date",
    "IMDb_URL", "unknown", "Action", "Adventure", "Animation",
    "Children", "Comedy", "Crime", "Documentary", "Drama",
    "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery",
    "Romance", "Sci-Fi", "Thriller", "War", "Western"
]


def load_ratings(ratings_path=None):

    if ratings_path is None:
        ratings_path = DATA_DIR / "u.data"

    ratings_path = Path(ratings_path)

    if not ratings_path.exists():
        raise FileNotFoundError(f"Ratings file not found: {ratings_path}")

    ratings = pd.read_csv(
        ratings_path,
        sep="\t",
        names=RATING_COLUMNS,
        header=None
    )

    if ratings.empty:
        raise ValueError("Ratings dataset is empty.")

    ratings["user_id"] = pd.to_numeric(
        ratings["user_id"], errors="raise"
    ).astype(int)

    ratings["movie_id"] = pd.to_numeric(
        ratings["movie_id"], errors="raise"
    ).astype(int)

    ratings["rating"] = pd.to_numeric(
        ratings["rating"], errors="raise"
    ).astype(float)

    if ratings.isnull().any().any():
        raise ValueError("Ratings dataset contains missing values.")

    if not ratings["rating"].between(1, 5).all():
        raise ValueError("Ratings must be between 1 and 5.")

    return ratings


def load_movies(movies_path=None):

    if movies_path is None:
        movies_path = DATA_DIR / "u.item"

    movies_path = Path(movies_path)

    if not movies_path.exists():
        raise FileNotFoundError(f"Movies file not found: {movies_path}")

    movies = pd.read_csv(
        movies_path,
        sep="|",
        encoding="latin-1",
        names=MOVIE_COLUMNS,
        header=None
    )

    if movies.empty:
        raise ValueError("Movie dataset is empty.")

    movies["movie_id"] = pd.to_numeric(
        movies["movie_id"], errors="raise"
    ).astype(int)

    movies["title"] = movies["title"].fillna("Unknown")

    return movies
