
from pathlib import Path
import sys

import pandas as pd
from surprise import Dataset, Reader, SVD, accuracy
from surprise.model_selection import GridSearchCV

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

DATA_DIR = ROOT_DIR / "data" / "ml-100k"

TRAIN_FILE = DATA_DIR / "u1.base"
TEST_FILE = DATA_DIR / "u1.test"

RATING_COLUMNS = [
    "user_id",
    "movie_id",
    "rating",
    "timestamp"
]


def tune_svd():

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

    reader = Reader(rating_scale=(1, 5))

    data = Dataset.load_from_df(
        train[["user_id", "movie_id", "rating"]],
        reader
    )

    param_grid = {
        "n_factors": [50, 100, 150],
        "n_epochs": [20, 30],
        "lr_all": [0.005, 0.01],
        "reg_all": [0.02, 0.05]
    }

    print("Starting SVD hyperparameter tuning...")
    print("Using 3-fold cross-validation on u1.base.")

    grid_search = GridSearchCV(
        SVD,
        param_grid,
        measures=["rmse", "mae"],
        cv=3,
        n_jobs=1
    )

    grid_search.fit(data)

    print("\nBest RMSE from cross-validation:")
    print(grid_search.best_score["rmse"])

    print("\nBest parameters:")
    print(grid_search.best_params["rmse"])

    best_params = grid_search.best_params["rmse"]

    # Train the selected model on all 80,000 training ratings.
    trainset = data.build_full_trainset()

    best_model = SVD(
        **best_params,
        random_state=42
    )

    best_model.fit(trainset)

    # Evaluate only once on the untouched test set.
    testset = list(
        test[
            ["user_id", "movie_id", "rating"]
        ].itertuples(index=False, name=None)
    )

    predictions = best_model.test(testset)

    rmse = accuracy.rmse(
        predictions,
        verbose=True
    )

    mae = accuracy.mae(
        predictions,
        verbose=True
    )

    print("\n========== TUNED SVD RESULTS ==========")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE:  {mae:.4f}")

    results = pd.DataFrame({
        "model": ["SVD Tuned"],
        "RMSE": [rmse],
        "MAE": [mae],
        "n_factors": [best_params["n_factors"]],
        "n_epochs": [best_params["n_epochs"]],
        "lr_all": [best_params["lr_all"]],
        "reg_all": [best_params["reg_all"]]
    })

    output_file = ROOT_DIR / "svd_tuning_results.csv"

    results.to_csv(output_file, index=False)

    print(f"\nSaved results to: {output_file}")


if __name__ == "__main__":
    tune_svd()
