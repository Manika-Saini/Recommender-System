
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.hybrid_recommender import HybridMovieRecommender, _minmax
from src.svd_recommender import SVDMovieRecommender


DATA_DIR = ROOT_DIR / "data" / "ml-100k"

TRAIN_FILE = DATA_DIR / "u1.base"
TEST_FILE = DATA_DIR / "u1.test"

RATING_COLUMNS = ["user_id", "movie_id", "rating", "timestamp"]

K = 5
USERS_TO_EVALUATE = 100

CF_WEIGHT = 0.7
CB_WEIGHT = 0.3


def precision_at_k(recommended, relevant, k):
    return len(set(recommended[:k]) & relevant) / k


def recall_at_k(recommended, relevant, k):
    if not relevant:
        return 0.0

    return len(set(recommended[:k]) & relevant) / len(relevant)


def ndcg_at_k(recommended, relevant, k):
    if not relevant:
        return 0.0

    hits = [
        1.0 if movie_id in relevant else 0.0
        for movie_id in recommended[:k]
    ]

    dcg = sum(
        rel / np.log2(rank + 2)
        for rank, rel in enumerate(hits)
    )

    ideal_hits = min(len(relevant), k)

    idcg = sum(
        1.0 / np.log2(rank + 2)
        for rank in range(ideal_hits)
    )

    return dcg / idcg if idcg else 0.0


def calculate_metrics(recommended, relevant):
    return {
        "precision@5": precision_at_k(recommended, relevant, K),
        "recall@5": recall_at_k(recommended, relevant, K),
        "ndcg@5": ndcg_at_k(recommended, relevant, K),
    }


def top_ids(scores, seen):
    ranked = sorted(
        (
            (int(movie_id), float(score))
            for movie_id, score in scores.items()
            if int(movie_id) not in seen
        ),
        key=lambda item: item[1],
        reverse=True,
    )

    return [movie_id for movie_id, _ in ranked]


def get_hybrid_recommendations(model, user_id):
    seen = set(
        int(x)
        for x in model.user_item.loc[user_id].dropna().index
    )

    cf_raw = model._collaborative_scores(user_id, seen)
    cb_raw = model._content_scores(user_id, seen)

    cf_norm = _minmax(cf_raw)
    cb_norm = _minmax(cb_raw)

    candidate_ids = set(cf_norm) | set(cb_norm)

    hybrid_scores = {
        movie_id: (
            CF_WEIGHT * cf_norm.get(movie_id, 0.0)
            + CB_WEIGHT * cb_norm.get(movie_id, 0.0)
        )
        for movie_id in candidate_ids
    }

    return {
        "Collaborative": top_ids(cf_raw, seen),
        "Content-based": top_ids(cb_raw, seen),
        "Hybrid": top_ids(hybrid_scores, seen),
    }


def get_popularity_recommendations(model, user_id):
    seen = set(
        int(x)
        for x in model.user_item.loc[user_id].dropna().index
    )

    popular = model.popularity.loc[
        ~model.popularity["movie_id"].isin(seen),
        "movie_id",
    ]

    return [int(x) for x in popular.tolist()]


def get_svd_recommendations(model, user_id):
    recommendations = model.recommend_movies(
        user_id,
        n=len(model.movies),
    )

    return recommendations["movie_id"].astype(int).tolist()


def evaluate():
    if not TRAIN_FILE.exists() or not TEST_FILE.exists():
        raise FileNotFoundError(
            "u1.base or u1.test was not found."
        )

    print("Loading training and test data...")

    train = pd.read_csv(
        TRAIN_FILE,
        sep="\t",
        names=RATING_COLUMNS,
    )

    test = pd.read_csv(
        TEST_FILE,
        sep="\t",
        names=RATING_COLUMNS,
    )

    relevant_by_user = (
        test[test["rating"] >= 4]
        .groupby("user_id")["movie_id"]
        .apply(lambda values: set(int(x) for x in values))
        .to_dict()
    )

    print("Training Hybrid model...")
    hybrid_model = HybridMovieRecommender(
        ratings_path=TRAIN_FILE
    )

    print("Training SVD model...")
    svd_model = SVDMovieRecommender(
        ratings_path=TRAIN_FILE
    )

    eligible_users = [
        int(user_id)
        for user_id, relevant in relevant_by_user.items()
        if relevant
        and user_id in hybrid_model.user_item.index
        and user_id in svd_model.seen_movies
    ]

    eligible_users.sort()

    if USERS_TO_EVALUATE > 0:
        eligible_users = eligible_users[:USERS_TO_EVALUATE]

    if not eligible_users:
        raise ValueError("No eligible users found.")

    print(f"\nEvaluating {len(eligible_users)} users...")
    print(f"Training ratings: {len(train):,}")
    print(f"Test ratings: {len(test):,}")
    print("Relevant rating threshold: >= 4")
    print(f"Recommendation cut-off: K = {K}")
    print(f"Hybrid weights: CF = {CF_WEIGHT}, CB = {CB_WEIGHT}")

    metric_rows = []

    for index, user_id in enumerate(eligible_users, start=1):

        relevant = relevant_by_user[user_id]

        recommendations = get_hybrid_recommendations(
            hybrid_model,
            user_id,
        )

        recommendations["Popularity"] = (
            get_popularity_recommendations(
                hybrid_model,
                user_id,
            )
        )

        recommendations["SVD"] = (
            get_svd_recommendations(
                svd_model,
                user_id,
            )
        )

        for model_name, recommended_ids in recommendations.items():

            metrics = calculate_metrics(
                recommended_ids,
                relevant,
            )

            metric_rows.append({
                "model": model_name,
                "user_id": user_id,
                **metrics,
            })

        if index % 20 == 0:
            print(f"Evaluated {index}/{len(eligible_users)} users")

    detailed = pd.DataFrame(metric_rows)

    summary = (
        detailed.groupby("model")[
            ["precision@5", "recall@5", "ndcg@5"]
        ]
        .mean()
        .reset_index()
        .sort_values(
            "ndcg@5",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    summary.insert(
        1,
        "users_evaluated",
        len(eligible_users),
    )

    summary.insert(2, "k", K)

    output_file = ROOT_DIR / "final_model_comparison.csv"
    detailed_file = ROOT_DIR / "final_model_comparison_detailed.csv"

    summary.to_csv(output_file, index=False)
    detailed.to_csv(detailed_file, index=False)

    print("\n========== FINAL MODEL COMPARISON ==========")

    print(
        summary.to_string(
            index=False,
            formatters={
                "precision@5": "{:.4f}".format,
                "recall@5": "{:.4f}".format,
                "ndcg@5": "{:.4f}".format,
            },
        )
    )

    print("\nSaved summary to:")
    print(output_file)

    print("\nSaved per-user results to:")
    print(detailed_file)

    return summary


if __name__ == "__main__":
    evaluate()
