import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

SEED = 42
DATA_PATH = "data/H2.csv"
ARTIFACT_DIR = Path("artifacts")
OUTPUT_DIR = Path("outputs")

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
    "DaysInWaitingList",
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
    "CustomerType",
]
TARGET = "ADR"


def load_data(path):
    df = pd.read_csv(path)
    df = df[(df[TARGET] > 0) & (df[TARGET] <= 500)].copy()
    df["Children"] = df["Children"].fillna(0)
    for col in ["Country", "Agent"]:
        df[col] = df[col].astype(str).str.strip().replace({"NULL": "Missing", "nan": "Missing"})
    df["Agent"] = df["Agent"].str.replace(r"\.0$", "", regex=True)
    return df


def build_pipeline(model):
    preprocessor = ColumnTransformer(
        [
            ("num", "passthrough", NUMERIC),
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                CATEGORICAL,
            ),
        ]
    )
    return Pipeline([("prep", preprocessor), ("model", model)])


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

    df = load_data(DATA_PATH)
    X = df[NUMERIC + CATEGORICAL]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )

    baseline = build_pipeline(
        RandomForestRegressor(random_state=SEED, n_jobs=-1)
    )
    start = time.time()
    baseline.fit(X_train, y_train)
    baseline_time = time.time() - start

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
        n_iter=8,
        scoring="neg_root_mean_squared_error",
        cv=3,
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

