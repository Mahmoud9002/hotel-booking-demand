"""Common evaluation for the team's Linear and Decision Tree regressors."""
import json
from time import perf_counter

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, cross_val_score

from src.regression.booking import split, ARTIFACT_DIR, OUTPUT_DIR
from src.regression.RandomForrest import build_pipeline, evaluate


def run(name, estimator, grid):
    X, xt, y, yt = split()
    baseline = build_pipeline(estimator)
    cv = dict(scoring="neg_root_mean_squared_error", cv=3, n_jobs=1, error_score="raise")
    base_score = -cross_val_score(baseline, X, y, **cv).mean()
    start = perf_counter()
    baseline.fit(X, y)
    fit = perf_counter() - start

    search = GridSearchCV(baseline, grid, **cv)
    start = perf_counter()
    search.fit(X, y)
    elapsed = perf_counter() - start
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    ARTIFACT_DIR.mkdir(exist_ok=True, parents=True)
    results = {}
    for variant, model, score, seconds in [
        ("baseline", baseline, base_score, fit),
        ("tuned", search.best_estimator_, -search.best_score_, search.refit_time_),
    ]:
        results[variant] = dict(test=evaluate(model, xt, yt), train=evaluate(model, X, y),
                                cv_rmse=score, train_seconds=seconds)
        joblib.dump(model, ARTIFACT_DIR / f"{name}_{variant}.joblib")
    results["tuned"].update(best_params=search.best_params_, search_seconds=elapsed)
    pd.DataFrame(search.cv_results_).to_csv(OUTPUT_DIR / f"{name}_search.csv", index=False)
    (OUTPUT_DIR / f"{name}_results.json").write_text(json.dumps(results, indent=2))
    print(results)
