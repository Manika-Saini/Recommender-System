
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.hybrid_recommender import HybridMovieRecommender, _minmax


DATA_DIR = ROOT_DIR / "data" / "ml-100k"
TRAIN_FILE = DATA_DIR / "u1.base"
TEST_FILE = DATA_DIR / "u1.test"

RATING_COLUMNS = ["user_id", "movie_id", "rating", "timestamp"]

K = 5
USERS_TO_EVALUATE = 100

# Candidate weights for validation-based optimization.
WEIGHTS = [
    0.0, 0.1, 0.2, 0.3, 0.4, 0.5,
    0.6, 0.7, 0.8, 0.9, 1.0
]


def precision_at_k(recommended, relevant, k):
    if k <= 0:
        raise ValueError("k must be greater than zero")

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

    return float(dcg / idcg) if idcg else 0.0


def top_ids(scores, seen, k):
    ranked = sorted(
        (
            (int(movie_id), float(score))
            for movie_id, score in scores.items()
            if int(movie_id) not in seen
        ),
        key=lambda item: item[1],
        reverse=True,
    )

    return [movie_id for movie_id, _ in ranked[:k]]


def get_raw_scores(model, user_id):
    seen = set(
        int(x)
        for x in model.user_item.loc[user_id].dropna().index
    )

    cf_raw = model._collaborative_scores(user_id, seen)
    cb_raw = model._content_scores(user_id, seen)

    cf_norm = _minmax(cf_raw)
    cb_norm = _minmax(cb_raw)

    return seen, cf_raw, cb_raw, cf_norm, cb_norm


def make_hybrid_recommendations(
    cf_norm,
    cb_norm,
    seen,
    cf_weight,
    k,
):
    cb_weight = 1.0 - cf_weight

    candidate_ids = set(cf_norm) | set(cb_norm)

    hybrid_scores = {
        movie_id: (
            cf_weight * cf_norm.get(movie_id, 0.0)
            + cb_weight * cb_norm.get(movie_id, 0.0)
        )
        for movie_id in candidate_ids
    }

    return top_ids(hybrid_scores, seen, k)


def get_recommendations(model, user_id, k, cf_weight):
    seen, cf_raw, cb_raw, cf_norm, cb_norm = get_raw_scores(
        model, user_id
    )

    popular = model.popularity.loc[
        ~model.popularity["movie_id"].isin(seen),
        "movie_id",
    ]

    popular_ids = [
        int(x) for x in popular.head(k).tolist()
    ]

    collaborative = top_ids(cf_raw, seen, k)
    content = top_ids(cb_raw, seen, k)

    hybrid = make_hybrid_recommendations(
        cf_norm,
        cb_norm,
        seen,
        cf_weight,
        k,
    )

    return {
        "Popularity": popular_ids,
        "Content-based": content,
        "Collaborative": collaborative,
        "Hybrid": hybrid,
    }


def calculate_metrics(recommended, relevant, k):
    return {
        "precision@k": precision_at_k(recommended, relevant, k),
        "recall@k": recall_at_k(recommended, relevant, k),
        "ndcg@k": ndcg_at_k(recommended, relevant, k),
    }


def create_validation_split(train):
    """
    Split u1.base into training and validation data.
    Keep at least one training rating for every user.
    """

    rng = np.random.default_rng(42)
    validation_indices = []

    for _, group in train.groupby("user_id"):
        if len(group) <= 1:
            continue

        n_validation = max(
            1,
            int(round(len(group) * 0.20))
        )

        n_validation = min(
            n_validation,
            len(group) - 1
        )

        selected = rng.choice(
            group.index.to_numpy(),
            size=n_validation,
            replace=False,
        )

        validation_indices.extend(selected.tolist())

    validation = train.loc[validation_indices].copy()
    training = train.drop(index=validation_indices).copy()

    return training, validation


def tune_hybrid_weights(train, k=5, users_to_evaluate=100):
    """
    Find the best CF/CB weight using validation data only.
    The final u1.test data is not used here.
    """

    training, validation = create_validation_split(train)

    relevant_by_user = (
        validation[validation["rating"] >= 4]
        .groupby("user_id")["movie_id"]
        .apply(lambda values: set(int(x) for x in values))
        .to_dict()
    )

    metric_users = []

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_file = Path(temp_dir) / "validation_train.tsv"

        training.to_csv(
            temp_file,
            sep="\t",
            header=False,
            index=False,
        )

        model = HybridMovieRecommender(
            ratings_path=temp_file
        )

        eligible_users = [
            int(user_id)
            for user_id, relevant in relevant_by_user.items()
            if relevant
            and user_id in model.user_item.index
            and model.user_item.loc[user_id].notna().sum() > 0
        ]

        eligible_users.sort()

        if users_to_evaluate > 0:
            eligible_users = eligible_users[:users_to_evaluate]

        if not eligible_users:
            raise ValueError(
                "No eligible users found in the validation split."
            )

        for user_id in eligible_users:
            relevant = relevant_by_user[user_id]

            seen, _, _, cf_norm, cb_norm = get_raw_scores(
                model,
                user_id,
            )

            for cf_weight in WEIGHTS:
                recommended = make_hybrid_recommendations(
                    cf_norm,
                    cb_norm,
                    seen,
                    cf_weight,
                    k,
                )

                metrics = calculate_metrics(
                    recommended,
                    relevant,
                    k,
                )

                metric_users.append({
                    "cf_weight": cf_weight,
                    "cb_weight": 1.0 - cf_weight,
                    "user_id": user_id,
                    **metrics,
                })

    detailed = pd.DataFrame(metric_users)

    summary = (
        detailed.groupby(
            ["cf_weight", "cb_weight"]
        )[["precision@k", "recall@k", "ndcg@k"]]
        .mean()
        .reset_index()
        .sort_values(
            "ndcg@k",
            ascending=False,
        )
    )

    output_file = ROOT_DIR / "weight_tuning_results.csv"
    summary.to_csv(output_file, index=False)

    print("\nVALIDATION — HYBRID WEIGHT OPTIMIZATION")
    print(f"Validation users evaluated: {len(eligible_users)}")
    print(f"Validation ratings: {len(validation):,}")
    print("\nWeight comparison:")

    print(
        summary.to_string(
            index=False,
            formatters={
                "cf_weight": "{:.1f}".format,
                "cb_weight": "{:.1f}".format,
                "precision@k": "{:.4f}".format,
                "recall@k": "{:.4f}".format,
                "ndcg@k": "{:.4f}".format,
            },
        )
    )

    best = summary.iloc[0]
    best_cf_weight = float(best["cf_weight"])

    print(
        f"\nBest validation weights: "
        f"CF = {best_cf_weight:.1f}, "
        f"CB = {1.0 - best_cf_weight:.1f}"
    )

    print(f"Saved weight results to: {output_file}")

    return best_cf_weight


def evaluate_final_test(
    train,
    test,
    cf_weight,
    k=5,
    users_to_evaluate=100,
):
    """
    Evaluate selected hybrid weights on untouched u1.test.
    """

    model = HybridMovieRecommender(
        ratings_path=TRAIN_FILE
    )

    relevant_by_user = (
        test[test["rating"] >= 4]
        .groupby("user_id")["movie_id"]
        .apply(lambda values: set(int(x) for x in values))
        .to_dict()
    )

    eligible_users = [
        int(user_id)
        for user_id, relevant in relevant_by_user.items()
        if relevant
        and user_id in model.user_item.index
        and model.user_item.loc[user_id].notna().sum() > 0
    ]

    eligible_users.sort()

    if users_to_evaluate > 0:
        eligible_users = eligible_users[:users_to_evaluate]

    if not eligible_users:
        raise ValueError(
            "No eligible users found in the test split."
        )

    metric_rows = []

    for user_id in eligible_users:
        relevant = relevant_by_user[user_id]

        recommendations = get_recommendations(
            model,
            user_id,
            k,
            cf_weight,
        )

        for model_name, recommended_ids in recommendations.items():
            metrics = calculate_metrics(
                recommended_ids,
                relevant,
                k,
            )

            metric_rows.append({
                "model": model_name,
                "user_id": user_id,
                **metrics,
            })

    detailed = pd.DataFrame(metric_rows)

    summary = (
        detailed.groupby("model")[
            ["precision@k", "recall@k", "ndcg@k"]
        ]
        .mean()
        .sort_values(
            "ndcg@k",
            ascending=False,
        )
        .reset_index()
    )

    summary.insert(1, "users_evaluated", len(eligible_users))
    summary.insert(2, "k", k)

    output_file = ROOT_DIR / "evaluation_results.csv"
    summary.to_csv(output_file, index=False)

    print("\nFINAL HELD-OUT TEST EVALUATION")
    print(f"Training ratings: {len(train):,}")
    print(f"Test ratings: {len(test):,}")
    print(f"Users evaluated: {len(eligible_users)}")
    print("Relevant rule: held-out rating >= 4")
    print(f"Cut-off: K = {k}")
    print(
        f"Selected hybrid weights: "
        f"CF = {cf_weight:.1f}, "
        f"CB = {1.0 - cf_weight:.1f}\n"
    )

    print(
        summary.to_string(
            index=False,
            formatters={
                "precision@k": "{:.4f}".format,
                "recall@k": "{:.4f}".format,
                "ndcg@k": "{:.4f}".format,
            },
        )
    )

    print(f"\nSaved final results to: {output_file}")

    return summary


def evaluate(k=K, users_to_evaluate=USERS_TO_EVALUATE):
    if not TRAIN_FILE.exists() or not TEST_FILE.exists():
        raise FileNotFoundError(
            "MovieLens split files u1.base and u1.test "
            "were not found in data/ml-100k."
        )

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

    # Step 1: Tune weights using validation data from u1.base.
    best_cf_weight = tune_hybrid_weights(
        train,
        k=k,
        users_to_evaluate=users_to_evaluate,
    )

    # Step 2: Evaluate selected weights on untouched u1.test.
    summary = evaluate_final_test(
        train,
        test,
        best_cf_weight,
        k=k,
        users_to_evaluate=users_to_evaluate,
    )

    print("\nRMSE is not included because these models")
    print("are evaluated as ranked recommendation systems.")

    return summary


if __name__ == "__main__":
    evaluate()
