import json
import sys
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.Classification.booking import NUMERICAL, CATEGORICAL, FEATURES, split, SEED
from src.PreProcessing import make_preprocessor

OUT = ROOT / "outputs/classification"
ART = ROOT / "artifacts"


def make_pipeline(**dynamic_params):
    params = dict(
        tree_method="hist",
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=1,
    )
    params.update(dynamic_params)
    return Pipeline([
        ("preprocessor", make_preprocessor(NUMERICAL, CATEGORICAL)),
        ("classifier", XGBClassifier(**params)),
    ])


def evaluate_model(model, x_test, y_test, name, save_figures=True):
    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)

    metrics = {
        "accuracy":  float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall":    float(recall_score(y_test, y_pred)),
        "f1":        float(f1_score(y_test, y_pred)),
        "roc_auc":   float(roc_auc_score(y_test, y_proba)),
        "pr_auc":    float(average_precision_score(y_test, y_proba)),
        "confusion_matrix": cm.tolist(),
    }

    if save_figures:
        OUT.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Not canceled", "Canceled"])
        ax.set_yticklabels(["Not canceled", "Canceled"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title(f"{name} — Confusion Matrix")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        fig.tight_layout()
        fig.savefig(OUT / f"{name}_confusion_matrix.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5, 4))
        RocCurveDisplay.from_estimator(model, x_test, y_test, ax=ax)
        ax.set_title(f"{name} — ROC (AUC={metrics['roc_auc']:.4f})")
        fig.tight_layout()
        fig.savefig(OUT / f"{name}_roc_curve.png", dpi=150)
        plt.close(fig)

    return metrics


def trial_parameters(trial):
    params = dict(
        n_estimators = trial.suggest_int("n_estimators", 200, 800, step=100),
        max_depth = trial.suggest_int("max_depth", 3, 10),
        learning_rate = trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        subsample = trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree = trial.suggest_float("colsample_bytree", 0.6, 1.0),
        min_child_weight = trial.suggest_int("min_child_weight", 1, 10),
        gamma = trial.suggest_float("gamma", 0.0, 0.5),
        reg_alpha = trial.suggest_float("reg_alpha", 0.0, 1.0),
        reg_lambda = trial.suggest_float("reg_lambda", 1.0, 3.0),)

    return params


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "data/H2.csv")
    train, val, test = split(df)
    x_train, y_train = train[FEATURES], train["IsCanceled"]
    x_val, y_val = val[FEATURES], val["IsCanceled"]
    x_test, y_test = test[FEATURES], test["IsCanceled"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # Evaluate the full pipeline so each fold learns its own preprocessing.
    # Run the five folds in parallel, with one worker per XGBoost model.
    xgb_untuned = make_pipeline(n_estimators=300, learning_rate=0.1, max_depth=6)
    untuned_cv = cross_val_score(
        xgb_untuned, x_train, y_train, cv=cv, scoring="roc_auc", n_jobs=5, error_score="raise"
    )

    # Tune on training folds only.
    def objective(trial):
        model = make_pipeline(**trial_parameters(trial))
        scores = cross_val_score(
            model, x_train, y_train, cv=cv, scoring="roc_auc", n_jobs=5, error_score="raise"
        )
        trial.set_user_attr("fold_auc", scores.tolist())
        return scores.mean()

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    start = perf_counter()
    study.optimize(objective, n_trials=40)
    duration = perf_counter() - start
    print(f"Best CV ROC-AUC: {study.best_value:.4f}")
    print(f"Best params: {study.best_params}")

    study.trials_dataframe().to_csv(OUT / "xgb_trials.csv", index=False)
    meta = {
        "best_params": study.best_params,
        "best_cv_roc_auc": study.best_value,
        "n_trials": len(study.trials),
        "search_seconds": duration,
        "untuned_cv_roc_auc_mean": float(untuned_cv.mean()),
        "untuned_cv_roc_auc_std": float(untuned_cv.std()),
    }
    (OUT / "xgb_tuning_meta.json").write_text(json.dumps(meta, indent=2))

    # Fit both models on the training split and save the pipelines for the GUI.
    xgb_tuned = make_pipeline(**study.best_params)
    tuned_cv = study.best_trial.user_attrs["fold_auc"]
    comparison = []
    for name, model, scores in [("untuned", xgb_untuned, untuned_cv), ("tuned", xgb_tuned, tuned_cv)]:
        start = perf_counter()
        model.fit(x_train, y_train)
        seconds = perf_counter() - start
        joblib.dump(model, ART / f"xgb_{name}_pipeline.joblib")

        metrics = evaluate_model(model, x_test, y_test, f"xgb_{name}")
        metrics["fit_seconds"] = seconds
        metrics["validation_auc"] = roc_auc_score(y_val, model.predict_proba(x_val)[:, 1])
        (OUT / f"xgb_{name}_metrics.json").write_text(json.dumps(metrics, indent=2))
        comparison.append({
            "Model": f"XGBoost ({name})",
            **metrics,
            "CV ROC-AUC mean": np.mean(scores),
            "CV ROC-AUC std": np.std(scores),
        })

    table = pd.DataFrame(comparison)
    table.to_csv(OUT / "xgb_comparison.csv", index=False)
    print(table.round(4))


if __name__ == "__main__":
    main()
