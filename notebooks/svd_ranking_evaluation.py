
from pathlib import Path
import sys
import math
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from surprise import Dataset, Reader, SVD
from src.data_loader import MovieLensDataLoader


DATA_DIR = ROOT_DIR / "data" / "ml-100k"
TRAIN_FILE = DATA_DIR / "u1.base"
TEST_FILE = DATA_DIR / "u1.test"

K = 5
USERS_TO_EVALUATE = 100


# Load training and test data
loader = MovieLensDataLoader(ratings_path=TRAIN_FILE)
train, movies = loader.load_data()

test = pd.read_csv(
    TEST_FILE,
    sep="\t",
    names=["user_id", "movie_id", "rating", "timestamp"]
)


# Train SVD only on u1.base
reader = Reader(rating_scale=(1, 5))

dataset = Dataset.load_from_df(
    train[["user_id", "movie_id", "rating"]],
    reader
)

trainset = dataset.build_full_trainset()

model = SVD(
    n_factors=50,
    n_epochs=20,
    lr_all=0.01,
    reg_all=0.05,
    random_state=42
)

model.fit(trainset)

print("SVD model trained successfully.")


# Identify relevant held-out movies
relevant_by_user = (
    test[test["rating"] >= 4]
    .groupby("user_id")["movie_id"]
    .apply(lambda values: set(int(x) for x in values))
    .to_dict()
)

# Training history for each user
seen_by_user = (
    train.groupby("user_id")["movie_id"]
    .apply(lambda values: set(int(x) for x in values))
    .to_dict()
)

# Match the exact user-selection logic in evaluation.py
eligible_users = [
    int(user_id)
    for user_id, relevant in relevant_by_user.items()
    if relevant and user_id in seen_by_user
]

eligible_users.sort()

if USERS_TO_EVALUATE > 0:
    eligible_users = eligible_users[:USERS_TO_EVALUATE]

if not eligible_users:
    raise ValueError("No eligible users found.")

all_movie_ids = movies["movie_id"].astype(int).tolist()

results = []

for user_id in eligible_users:

    seen = seen_by_user[user_id]
    relevant = relevant_by_user[user_id]

    # Exclude movies already rated in training data
    candidates = [
        movie_id for movie_id in all_movie_ids
        if movie_id not in seen
    ]

    # Predict ratings and rank candidates
    predictions = [
        (movie_id, model.predict(user_id, movie_id).est)
        for movie_id in candidates
    ]

    predictions.sort(key=lambda item: item[1], reverse=True)

    recommended = [
        movie_id for movie_id, score in predictions[:K]
    ]

    hits = len(set(recommended) & relevant)

    precision = hits / K
    recall = hits / len(relevant)

    # Same binary NDCG calculation as evaluation.py
    dcg = sum(
        (1 / math.log2(rank + 2))
        for rank, movie_id in enumerate(recommended)
        if movie_id in relevant
    )

    ideal_hits = min(len(relevant), K)

    idcg = sum(
        1 / math.log2(rank + 2)
        for rank in range(ideal_hits)
    )

    ndcg = dcg / idcg if idcg else 0.0

    results.append({
        "model": "SVD",
        "user_id": user_id,
        "precision@k": precision,
        "recall@k": recall,
        "ndcg@k": ndcg
    })


# Detailed user-level results
detailed = pd.DataFrame(results)

# Average results across the same 100 users
summary = (
    detailed[["precision@k", "recall@k", "ndcg@k"]]
    .mean()
    .to_frame()
    .T
)

summary.insert(0, "model", "SVD")
summary.insert(1, "users_evaluated", len(eligible_users))
summary.insert(2, "k", K)

print("\n========== FAIR SVD RANKING EVALUATION ==========")
print(f"Training ratings: {len(train)}")
print(f"Test ratings: {len(test)}")
print(f"Users evaluated: {len(eligible_users)}")
print("Relevant threshold: >= 4")
print(f"K: {K}")

print("\nResults:")
print(summary.to_string(index=False, formatters={
    "precision@k": "{:.4f}".format,
    "recall@k": "{:.4f}".format,
    "ndcg@k": "{:.4f}".format
}))

detailed.to_csv(
    ROOT_DIR / "svd_ranking_user_results.csv",
    index=False
)

summary.to_csv(
    ROOT_DIR / "svd_ranking_evaluation_results.csv",
    index=False
)

print("\nResults saved successfully.")
