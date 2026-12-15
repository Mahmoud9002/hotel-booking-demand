import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

SRC_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from PreProcessing import make_preprocessor


SEED = 42
EXCLUDED_FEATURES = [
    "ADR",
    "IsCanceled",
    "Hotel",
    "ReservationStatus",
    "ReservationStatusDate",
    "AssignedRoomType",
    "Agent",
    "Country",
    "ArrivalDateYear",
]


def calculate_metrics(target, prediction):
    mse = mean_squared_error(target, prediction)
    return {
        "MAE": float(mean_absolute_error(target, prediction)),
        "MSE": float(mse),
        "RMSE": float(mse**0.5),
        "R2": float(r2_score(target, prediction)),
    }


def main():
    data = pd.read_csv(PROJECT_DIR / "data" / "H2.csv")
    features = data.drop(columns=EXCLUDED_FEATURES, errors="ignore")
    target = data["ADR"]
    numerical_columns = features.select_dtypes(include="number").columns.tolist()
    categorical_columns = features.select_dtypes(exclude="number").columns.tolist()
    train_features, test_features, train_target, test_target = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=SEED,
    )
    cv = KFold(n_splits=3, shuffle=True, random_state=SEED)

    def build_pipeline():
        return Pipeline([
            ("preprocessor", make_preprocessor(numerical_columns, categorical_columns)),
            ("regressor", LinearRegression()),
        ])

    baseline = build_pipeline()
    baseline_start = time.perf_counter()
    baseline_cv = cross_validate(
        baseline,
        train_features,
        train_target,
        cv=cv,
        scoring={
            "mae": "neg_mean_absolute_error",
            "mse": "neg_mean_squared_error",
            "rmse": "neg_root_mean_squared_error",
            "r2": "r2",
        },
        n_jobs=1,
    )
    baseline.fit(train_features, train_target)
    baseline_test = calculate_metrics(
        test_target,
        baseline.predict(test_features),
    )

    search = GridSearchCV(
        build_pipeline(),
        {"regressor__fit_intercept": [True, False]},
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=1,
        refit=True,
    )
    tuned_start = time.perf_counter()
    search.fit(train_features, train_target)
    tuned = search.best_estimator_
    tuned_test = calculate_metrics(
        test_target,
        tuned.predict(test_features),
    )

    results = {
        "excluded_features": EXCLUDED_FEATURES,
        "seed": SEED,
        "baseline": {
            "cv_rmse": float(-baseline_cv["test_rmse"].mean()),
            "test": baseline_test,
            "seconds": time.perf_counter() - baseline_start,
        },
        "tuned": {
            "cv_rmse": float(-search.best_score_),
            "test": tuned_test,
            "seconds": time.perf_counter() - tuned_start,
            "best_params": search.best_params_,
        },
    }

    artifact_dir = PROJECT_DIR / "artifacts"
    output_dir = PROJECT_DIR / "outputs"
    artifact_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)
    joblib.dump(baseline, artifact_dir / "linear_regression_baseline.joblib")
    joblib.dump(tuned, artifact_dir / "linear_regression_tuned.joblib")
    (output_dir / "linear_regression_results.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
