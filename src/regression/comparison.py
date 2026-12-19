"""Shared pipeline and metrics for the three ADR models."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from src.PreProcessing import make_preprocessor
from src.regression.booking import ARTIFACT_DIR, OUTPUT_DIR, NUMERIC, CATEGORICAL


def build_pipeline(model):
    # Keep the same dense representation for all three regressors.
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


def save_results(name, baseline, search, results):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(baseline, ARTIFACT_DIR / f"{name}_baseline.joblib")
    joblib.dump(search.best_estimator_, ARTIFACT_DIR / f"{name}_tuned.joblib")
    pd.DataFrame(search.cv_results_).to_csv(OUTPUT_DIR / f"{name}_search.csv", index=False)
    (OUTPUT_DIR / f"{name}_results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
