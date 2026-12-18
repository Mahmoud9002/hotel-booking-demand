import json
import time
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = BASE_DIR / "data" / "H2.csv"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.PreProcessing import make_preprocessor

SEED = 42
ARTIFACT_DIR = BASE_DIR / "artifacts" / "regression"
OUTPUT_DIR = BASE_DIR / "outputs" / "regression"

NUMERIC = [
    "LeadTime",
    "ArrivalDateYear",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
]
CATEGORICAL = [
    "ArrivalDateMonth",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "DepositType",
    "Agent",
]
TARGET = "ADR"



def build_pipeline(model):
    
    return Pipeline([("prep", make_preprocessor(NUMERIC,CATEGORICAL)), ("model", model)])


def evaluate(pipeline, X, y):
    pred = pipeline.predict(X)
    mse = mean_squared_error(y, pred)
    return {
        "MAE": float(mean_absolute_error(y, pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y, pred)),
    }


def main():
    ARTIFACT_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    X = df[NUMERIC + CATEGORICAL]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )

    baseline = build_pipeline(RandomForestRegressor(random_state=SEED, n_jobs=-1))
    start = time.time()
    baseline.fit(X_train, y_train)
    baseline_time = time.time() - start

    baseline_cv = cross_val_score(
        baseline, X_train, y_train,
        scoring="neg_root_mean_squared_error",
        cv=3, n_jobs=-1
    )
    baseline_cv_rmse = float(-baseline_cv.mean())
    baseline_cv_std = float(baseline_cv.std())
    param_distributions = {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [10, 20, 30, None],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", 0.5, 1.0],
    }
    search = RandomizedSearchCV(
        build_pipeline(RandomForestRegressor(random_state=SEED, n_jobs=-1)),
        param_distributions=param_distributions,
        n_iter=20,
        scoring="neg_root_mean_squared_error",
        cv=5,
        random_state=SEED,
        n_jobs=1,
        verbose=1,
    )
    start = time.time()
    search.fit(X_train, y_train)
    tuned_time = time.time() - start
    tuned = search.best_estimator_

    results = {
        "baseline": {
            "test": evaluate(baseline, X_test, y_test),
            "train": evaluate(baseline, X_train, y_train),
            "cv_rmse": baseline_cv_rmse,
            "cv_rmse_std": baseline_cv_std,
            "train_seconds": baseline_time,
            "params": baseline.named_steps["model"].get_params(),
        },
        "tuned": {
            "test": evaluate(tuned, X_test, y_test),
            "train": evaluate(tuned, X_train, y_train),
            "cv_rmse": float(-search.best_score_),
            "search_seconds": tuned_time,
            "best_params": search.best_params_,
        },
    }

    joblib.dump(baseline, ARTIFACT_DIR / "regression_baseline.joblib")
    joblib.dump(tuned, ARTIFACT_DIR / "regression_tuned.joblib")
    with open(OUTPUT_DIR / "regression_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    table = pd.DataFrame(
        {
            "baseline": results["baseline"]["test"],
            "tuned": results["tuned"]["test"],
        }
    ).T
    print(table.round(3))
    print(search.best_params_)


if __name__ == "__main__":
    main()

