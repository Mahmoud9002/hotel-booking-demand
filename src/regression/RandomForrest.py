import json
import time
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score


BASE_DIR = Path(__file__).resolve().parents[2]


if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.PreProcessing import make_preprocessor

from src.regression.booking import (SEED, NUMERIC, CATEGORICAL, TARGET, split,
                                    OUTPUT_DIR, ARTIFACT_DIR)


def build_pipeline(model):
    # Same encoded values as the shared factory, stored densely for faster tree fits.
    prep = make_preprocessor(NUMERIC, CATEGORICAL).set_params(sparse_threshold=0)
    return Pipeline([("prep", prep), ("model", model)])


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
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = split()

    baseline = build_pipeline(RandomForestRegressor(random_state=SEED, n_jobs=-1))
    start = time.time()
    baseline.fit(X_train, y_train)
    baseline_time = time.time() - start

    baseline_cv = cross_val_score(
        baseline, X_train, y_train,
        scoring="neg_root_mean_squared_error",
        cv=3, n_jobs=1
    )
    baseline_cv_rmse = float(-baseline_cv.mean())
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
        cv=3,
        random_state=SEED,
        n_jobs=1,
        error_score="raise", verbose=2,
    )
    start = time.time()
    search.fit(X_train, y_train)
    tuned_time = time.time() - start
    tuned = search.best_estimator_
    pd.DataFrame(search.cv_results_).to_csv(OUTPUT_DIR / "forest_search.csv", index=False)

    results = {
        "baseline": {
            "test": evaluate(baseline, X_test, y_test),
            "train": evaluate(baseline, X_train, y_train),
            "cv_rmse": baseline_cv_rmse,
            "train_seconds": baseline_time,
            "params": baseline.named_steps["model"].get_params(),
        },
        "tuned": {
            "test": evaluate(tuned, X_test, y_test),
            "train": evaluate(tuned, X_train, y_train),
            "cv_rmse": float(-search.best_score_),
            "search_seconds": tuned_time,
            "train_seconds": search.refit_time_,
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

