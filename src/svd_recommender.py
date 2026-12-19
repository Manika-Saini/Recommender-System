
from surprise import Dataset, Reader, SVD

from src.data_loader import MovieLensDataLoader


class SVDMovieRecommender:

    def __init__(self, ratings_path=None):

        loader = MovieLensDataLoader(
            ratings_path=ratings_path
        )

        ratings, movies = loader.load_data()

        reader = Reader(rating_scale=(1, 5))

        data = Dataset.load_from_df(
            ratings[["user_id", "movie_id", "rating"]],
            reader
        )

        trainset = data.build_full_trainset()

        self.model = SVD(
            n_factors=50,
            n_epochs=20,
            lr_all=0.01,
            reg_all=0.05,
            random_state=42
        )

        self.model.fit(trainset)

        self.movies = movies[["movie_id", "title"]].copy()

        self.ratings = ratings

        self.seen_movies = (
            ratings.groupby("user_id")["movie_id"]
            .apply(set)
            .to_dict()
        )

    def predict_rating(self, user_id, movie_id):

        prediction = self.model.predict(
            int(user_id),
            int(movie_id)
        )

        return round(prediction.est, 2)

    def recommend_movies(self, user_id, n=10):

        user_id = int(user_id)

        if user_id not in self.seen_movies:
            return self.movies.head(n).assign(
                predicted_rating=None
            )

        seen = self.seen_movies[user_id]

        candidates = self.movies[
            ~self.movies["movie_id"].isin(seen)
        ].copy()

        candidates["predicted_rating"] = candidates[
            "movie_id"
        ].apply(
            lambda movie_id: self.predict_rating(
                user_id, movie_id
            )
        )

        candidates = candidates.sort_values(
            "predicted_rating",
            ascending=False
        )

        return candidates.head(n).reset_index(drop=True)
