from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "ml-100k"

RATING_COLUMNS = ["user_id", "movie_id", "rating", "timestamp"]
MOVIE_COLUMNS = [
    "movie_id", "title", "release_date", "video_release_date", "IMDb_URL",
    "unknown", "Action", "Adventure", "Animation", "Children", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
    "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
]
GENRE_COLUMNS = MOVIE_COLUMNS[5:]


def _minmax(scores: Dict[int, float]) -> Dict[int, float]:
    """Normalize a dictionary of item scores to the [0, 1] range."""
    if not scores:
        return {}

    values = np.asarray(list(scores.values()), dtype=float)
    finite_mask = np.isfinite(values)
    if not finite_mask.any():
        return {int(key): 0.0 for key in scores}

    finite_values = values[finite_mask]
    low = float(finite_values.min())
    high = float(finite_values.max())

    if np.isclose(low, high):
        return {
            int(key): (1.0 if np.isfinite(value) and value > 0 else 0.0)
            for key, value in scores.items()
        }

    return {
        int(key): (
            (float(value) - low) / (high - low)
            if np.isfinite(value) else 0.0
        )
        for key, value in scores.items()
    }


class HybridMovieRecommender:
    """
    MovieLens hybrid recommender.

    Parameters
    ----------
    min_popularity_ratings:
        Bayesian popularity smoothing parameter.
    n_neighbors:
        Maximum number of similar users used by collaborative filtering.
    ratings_path:
        Optional path to a ratings file. This is useful for leakage-safe
        evaluation with u1.base. If omitted, data/ml-100k/u.data is used.
    movies_path:
        Optional path to the MovieLens movie metadata file. If omitted,
        data/ml-100k/u.item is used.
    """

    def __init__(
        self,
        min_popularity_ratings: int = 20,
        n_neighbors: int = 30,
        ratings_path: str | Path | None = None,
        movies_path: str | Path | None = None,
    ) -> None:
        if min_popularity_ratings < 0:
            raise ValueError("min_popularity_ratings cannot be negative.")
        if n_neighbors <= 0:
            raise ValueError("n_neighbors must be greater than zero.")

        self.min_popularity_ratings = int(min_popularity_ratings)
        self.n_neighbors = int(n_neighbors)

        self.ratings_path = (
            Path(ratings_path) if ratings_path is not None else DATA_DIR / "u.data"
        )
        self.movies_path = (
            Path(movies_path) if movies_path is not None else DATA_DIR / "u.item"
        )

        if not self.ratings_path.exists():
            raise FileNotFoundError(f"Ratings file not found: {self.ratings_path}")
        if not self.movies_path.exists():
            raise FileNotFoundError(f"Movies file not found: {self.movies_path}")

        self.ratings = pd.read_csv(
            self.ratings_path,
            sep="\t",
            names=RATING_COLUMNS,
            header=None,
        )
        self.movies = pd.read_csv(
            self.movies_path,
            sep="|",
            encoding="latin-1",
            names=MOVIE_COLUMNS,
            header=None,
        )

        # Ensure IDs and ratings have consistent numeric types.
        self.ratings["user_id"] = pd.to_numeric(
            self.ratings["user_id"], errors="raise"
        ).astype(int)
        self.ratings["movie_id"] = pd.to_numeric(
            self.ratings["movie_id"], errors="raise"
        ).astype(int)
        self.ratings["rating"] = pd.to_numeric(
            self.ratings["rating"], errors="raise"
        ).astype(float)
        self.movies["movie_id"] = pd.to_numeric(
            self.movies["movie_id"], errors="raise"
        ).astype(int)

        self.movies["genres"] = self.movies[GENRE_COLUMNS].apply(
            lambda row: " ".join(
                genre for genre in GENRE_COLUMNS if row[genre] == 1
            ),
            axis=1,
        )

        self.movie_ids = self.movies["movie_id"].astype(int).tolist()
        self.movie_id_to_index = {
            int(movie_id): index
            for index, movie_id in enumerate(self.movies["movie_id"])
        }
        self.title_by_id = self.movies.set_index("movie_id")["title"].to_dict()

        self.user_item = self.ratings.pivot_table(
            index="user_id",
            columns="movie_id",
            values="rating",
            aggfunc="mean",
        )
        self.user_means = self.user_item.mean(axis=1)

        centered = self.user_item.sub(self.user_means, axis=0).fillna(0.0)
        self.user_similarity = pd.DataFrame(
            cosine_similarity(centered),
            index=centered.index,
            columns=centered.index,
        )

        vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b[\w-]+\b")
        self.genre_matrix = vectorizer.fit_transform(
            self.movies["genres"].fillna("")
        )
        self.content_similarity = cosine_similarity(self.genre_matrix)

        self.popularity = self._build_popularity_table()

    def _build_popularity_table(self) -> pd.DataFrame:
        stats = self.ratings.groupby("movie_id")["rating"].agg(["mean", "count"])

        if stats.empty:
            raise ValueError("The ratings dataset is empty.")

        global_mean = float(self.ratings["rating"].mean())
        m = self.min_popularity_ratings

        stats["popularity_score"] = (
            (stats["count"] / (stats["count"] + m)) * stats["mean"]
            + (m / (stats["count"] + m)) * global_mean
        )

        stats = stats.reset_index().merge(
            self.movies[["movie_id", "title", "genres"]],
            on="movie_id",
            how="left",
        )
        return stats.sort_values(
            ["popularity_score", "count"],
            ascending=False,
        ).reset_index(drop=True)

    def popular_movies(self, n: int = 10) -> pd.DataFrame:
        if n <= 0:
            raise ValueError("n must be greater than zero.")

        result = self.popularity.head(n).copy()
        result = result.rename(
            columns={"mean": "avg_rating", "count": "rating_count"}
        )
        result["score"] = result["popularity_score"]
        result["reason"] = "Popular with MovieLens users"

        return result[
            [
                "movie_id", "title", "score", "avg_rating",
                "rating_count", "genres", "reason",
            ]
        ]

    def _collaborative_scores(
        self,
        user_id: int,
        seen: set[int],
    ) -> Dict[int, float]:
        if user_id not in self.user_similarity.index:
            return {}

        similarities = self.user_similarity.loc[user_id].drop(
            labels=[user_id], errors="ignore"
        )
        neighbors = similarities[similarities > 0].nlargest(self.n_neighbors)

        scores: Dict[int, float] = {}
        for neighbor_id, similarity in neighbors.items():
            neighbor_ratings = self.user_item.loc[neighbor_id].dropna()
            neighbor_mean = float(self.user_means.loc[neighbor_id])

            for movie_id, rating in neighbor_ratings.items():
                movie_id = int(movie_id)
                if movie_id in seen or float(rating) < 4:
                    continue

                contribution = (
                    float(similarity)
                    * max(float(rating) - neighbor_mean, 0.0)
                )
                scores[movie_id] = scores.get(movie_id, 0.0) + contribution

        return scores

    def _content_scores(self, user_id: int, seen: set[int]) -> Dict[int, float]:

        user_ratings = self.user_item.loc[user_id].dropna()

        liked = [
            (int(movie_id), float(rating))
            for movie_id, rating in user_ratings.items()
            if rating >= 4
        ]

        disliked = [
            (int(movie_id), float(rating))
            for movie_id, rating in user_ratings.items()
            if rating <= 2
        ]

        if not liked:
            return {}

        genre_profile = np.zeros(self.genre_matrix.shape[1])

        for movie_id, rating in liked:
            index = self.movie_id_to_index.get(movie_id)

            if index is not None:
                weight = rating - 3.0
                genre_profile += (
                    self.genre_matrix[index].toarray().ravel() * weight
                )

        for movie_id, rating in disliked:
            index = self.movie_id_to_index.get(movie_id)

            if index is not None:
                weight = 3.0 - rating
                genre_profile -= (
                    self.genre_matrix[index].toarray().ravel() * weight
                )

   
        genre_profile = np.maximum(genre_profile, 0)

        if np.linalg.norm(genre_profile) == 0:
            return {}

        similarities = cosine_similarity(
            genre_profile.reshape(1, -1),
            self.genre_matrix
        ).flatten()

        scores = {}

        for index, similarity in enumerate(similarities):
            movie_id = int(self.movie_ids[index])

            if movie_id in seen:
                continue

            if similarity > 0:
                scores[movie_id] = float(similarity)

        return scores



    def recommend_movies(self, user_id: int, n: int = 10) -> pd.DataFrame:
        try:
            user_id = int(user_id)
        except (TypeError, ValueError):
            raise ValueError("user_id must be an integer.") from None

        if n <= 0:
            raise ValueError("n must be greater than zero.")

        if user_id not in self.user_item.index:
            result = self.popular_movies(n)
            result["reason"] = (
                "Popular pick (new user: no rating history yet)"
            )
            return result

        seen = {
            int(movie_id)
            for movie_id in self.user_item.loc[user_id].dropna().index
        }

        if not seen:
            result = self.popular_movies(n)
            result["reason"] = "Popular pick (no movie ratings available)"
            return result

        collaborative_raw = self._collaborative_scores(user_id, seen)
        content_raw = self._content_scores(user_id, seen)

        candidate_ids = set(collaborative_raw) | set(content_raw)

        if not candidate_ids:
            result = self.popular_movies(
                min(len(self.popularity), n + len(seen))
            )
            result = result[~result["movie_id"].isin(seen)].head(n).copy()
            result["reason"] = (
                "Popular pick (not enough preference data yet)"
            )
            return result

        collaborative = _minmax(collaborative_raw)
        content = _minmax(content_raw)

        rows = []
        for movie_id in candidate_ids:
            cf_score = collaborative.get(movie_id, 0.0)
            content_score = content.get(movie_id, 0.0)
            hybrid_score = 0.60 * cf_score + 0.40 * content_score

            if cf_score > content_score:
                reason = "Users with similar taste also liked this"
            elif content_score > 0:
                reason = "Similar genres to movies you liked"
            else:
                reason = "Recommended by the hybrid model"

            rows.append(
                (
                    int(movie_id),
                    float(hybrid_score),
                    float(cf_score),
                    float(content_score),
                    reason,
                )
            )

        scores = pd.DataFrame(
            rows,
            columns=[
                "movie_id",
                "score",
                "collaborative_score",
                "content_score",
                "reason",
            ],
        )

        result = scores.merge(
            self.movies[["movie_id", "title", "genres"]],
            on="movie_id",
            how="left",
        )
        result = result.merge(
            self.popularity[["movie_id", "mean", "count"]],
            on="movie_id",
            how="left",
        ).rename(
            columns={"mean": "avg_rating", "count": "rating_count"}
        )

        result = result.sort_values(
            ["score", "rating_count"],
            ascending=False,
            na_position="last",
        ).head(n).reset_index(drop=True)

        return result[
            [
                "movie_id", "title", "score", "avg_rating",
                "rating_count", "genres", "reason",
                "collaborative_score", "content_score",
            ]
        ]

recommender = HybridMovieRecommender()


def hybrid_recommend(user_id: int, n: int = 5) -> list[str]:
    return recommender.recommend_movies(user_id, n)["title"].tolist()


def recommend_movies(user_id: int, n: int = 10) -> pd.DataFrame:
    return recommender.recommend_movies(user_id, n)


def popular_movies(n: int = 10) -> pd.DataFrame:
    return recommender.popular_movies(n)
