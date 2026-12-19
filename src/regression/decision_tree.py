import sys
from pathlib import Path
from time import perf_counter

from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.tree import DecisionTreeRegressor

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.regression.booking import split, SEED
from src.regression.comparison import build_pipeline, evaluate, save_results


def main():
    train_features, test_features, train_target, test_target = split()

    # Baseline on the same 80/20 split as the other ADR models.
    baseline = build_pipeline(DecisionTreeRegressor(random_state=SEED))
    baseline_cv = cross_val_score(
        baseline, train_features, train_target,
        scoring="neg_root_mean_squared_error", cv=3, n_jobs=1, error_score="raise",
    )
    start = perf_counter()
    baseline.fit(train_features, train_target)
    baseline_time = perf_counter() - start

    # GridSearchCV refits the best setting on all training rows.
    search = GridSearchCV(
        baseline,
        {
            "model__max_depth": [None, 10, 20],
            "model__min_samples_leaf": [1, 5],
        },
        scoring="neg_root_mean_squared_error",
        cv=3,
        n_jobs=1,
        error_score="raise",
    )
    start = perf_counter()
    search.fit(train_features, train_target)
    search_time = perf_counter() - start
    tuned = search.best_estimator_

    results = {
        "baseline": {
            "test": evaluate(baseline, test_features, test_target),
            "train": evaluate(baseline, train_features, train_target),
            "cv_rmse": float(-baseline_cv.mean()),
            "train_seconds": baseline_time,
        },
        "tuned": {
            "test": evaluate(tuned, test_features, test_target),
            "train": evaluate(tuned, train_features, train_target),
            "cv_rmse": float(-search.best_score_),
            "train_seconds": search.refit_time_,
            "best_params": search.best_params_,
            "search_seconds": search_time,
        },
    }
    save_results("decision_tree", baseline, search, results)


if __name__ == "__main__":
    main()
