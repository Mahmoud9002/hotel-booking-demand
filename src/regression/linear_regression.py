import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

SRC_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from PreProcessing import make_preprocessor


SEED = 42
DROP_COLUMNS = [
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


def get_metrics(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "MSE": float(mse),
        "RMSE": float(mse**0.5),
        "R2": float(r2_score(actual, predicted)),
    }


def make_pipeline(numeric_columns, categorical_columns):
    return Pipeline([
        (
            "preprocessor",
            make_preprocessor(numeric_columns, categorical_columns),
        ),
        ("regressor", LinearRegression()),
    ])


def main():
    data = pd.read_csv(PROJECT_DIR / "data" / "H2.csv")
    features = data.drop(columns=DROP_COLUMNS, errors="ignore")
    target = data["ADR"]
    numeric_columns = features.select_dtypes(include="number").columns.tolist()
    categorical_columns = features.select_dtypes(exclude="number").columns.tolist()
    train_features, test_features, train_target, test_target = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=SEED,
    )

    baseline = make_pipeline(numeric_columns, categorical_columns)
    baseline_cv_rmse = float(
        -cross_val_score(
            baseline,
            train_features,
            train_target,
            cv=3,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        ).mean()
    )
    baseline.fit(train_features, train_target)
    baseline_test = get_metrics(
        test_target,
        baseline.predict(test_features),
    )

    search = GridSearchCV(
        make_pipeline(numeric_columns, categorical_columns),
        {"regressor__fit_intercept": [True, False]},
        scoring="neg_root_mean_squared_error",
        cv=3,
        refit=True,
        n_jobs=1,
    )
    search.fit(train_features, train_target)
    tuned = search.best_estimator_
    tuned_test = get_metrics(
        test_target,
        tuned.predict(test_features),
    )

    results = {
        "baseline": {
            "cv_rmse": baseline_cv_rmse,
            "test": baseline_test,
        },
        "tuned": {
            "cv_rmse": float(-search.best_score_),
            "test": tuned_test,
            "best_params": search.best_params_,
        },
    }

    artifacts = PROJECT_DIR / "artifacts"
    outputs = PROJECT_DIR / "outputs"
    artifacts.mkdir(exist_ok=True)
    outputs.mkdir(exist_ok=True)
    joblib.dump(baseline, artifacts / "linear_regression_baseline.joblib")
    joblib.dump(tuned, artifacts / "linear_regression_tuned.joblib")
    (outputs / "linear_regression_results.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
