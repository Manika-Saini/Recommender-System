
from pathlib import Path
import sys

import pandas as pd
from surprise import accuracy

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.svd_recommender import SVDMovieRecommender


DATA_DIR = ROOT_DIR / "data" / "ml-100k"

TRAIN_FILE = DATA_DIR / "u1.base"
TEST_FILE = DATA_DIR / "u1.test"

RATING_COLUMNS = [
    "user_id",
    "movie_id",
    "rating",
    "timestamp"
]


def evaluate_svd():

    train = pd.read_csv(
        TRAIN_FILE,
        sep="\t",
        names=RATING_COLUMNS
    )

    test = pd.read_csv(
        TEST_FILE,
        sep="\t",
        names=RATING_COLUMNS
    )

    print("Training SVD model...")

    recommender = SVDMovieRecommender(
        ratings_path=TRAIN_FILE
    )

    testset = list(
        test[
            ["user_id", "movie_id", "rating"]
        ].itertuples(index=False, name=None)
    )

    print("\nGenerating predictions...")

    predictions = recommender.model.test(testset)

    rmse = accuracy.rmse(
        predictions,
        verbose=True
    )

    mae = accuracy.mae(
        predictions,
        verbose=True
    )

    print("\n========== SVD EVALUATION ==========")

    print(f"Training ratings : {len(train)}")
    print(f"Testing ratings  : {len(test)}")
    print(f"RMSE             : {rmse:.4f}")
    print(f"MAE              : {mae:.4f}")

    results = pd.DataFrame({
        "model": ["SVD"],
        "RMSE": [rmse],
        "MAE": [mae]
    })

    output_file = ROOT_DIR / "svd_evaluation_results.csv"

    results.to_csv(output_file, index=False)

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    evaluate_svd()
