import optuna
import joblib
import json
import sys
from time import perf_counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs/classification"
ART = ROOT / "artifacts"
from src.Classification.booking import NUMERICAL, CATEGORICAL, FEATURES, split, SEED
import matplotlib.pyplot as plt
from src.PreProcessing import make_preprocessor
import numpy as np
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
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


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
    train, val, test = split(pd.read_csv(ROOT / "data/H2.csv"))
    x, y = train[FEATURES], train.IsCanceled
    folds = []
    # The trials vary only the estimator. Fit each encoder on its own training fold once.
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=SEED).split(x, y):
        prep = make_preprocessor(NUMERICAL, CATEGORICAL)
        folds.append((prep.fit_transform(x.iloc[tr]), y.iloc[tr],
                      prep.transform(x.iloc[va]), y.iloc[va]))

    def fold_auc(params, a, b, c, d):
        model = make_pipeline(**params)["classifier"].fit(a, b)
        return roc_auc_score(d, model.predict_proba(c)[:, 1])

    def scores(params):
        return joblib.Parallel(n_jobs=5, prefer="threads")(
            joblib.delayed(fold_auc)(params, *fold) for fold in folds)

    def objective(trial):
        values = scores(trial_parameters(trial))
        trial.set_user_attr("fold_auc", values)
        return float(np.mean(values))

    baseline = dict(n_estimators=300, learning_rate=0.1, max_depth=6)
    base_cv = scores(baseline)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    start = perf_counter()
    study.optimize(objective, n_trials=40)
    duration = perf_counter() - start
    study.trials_dataframe().to_csv(OUT / "xgb_trials.csv", index=False)
    best_cv = study.best_trial.user_attrs["fold_auc"]
    meta = dict(best_params=study.best_params, best_cv_roc_auc=study.best_value,
                n_trials=len(study.trials), search_seconds=duration,
                untuned_cv_roc_auc_mean=float(np.mean(base_cv)),
                untuned_cv_roc_auc_std=float(np.std(base_cv)))
    records = []
    for variant, params, values in [("untuned", baseline, base_cv),
                                     ("tuned", study.best_params, best_cv)]:
        start = perf_counter()
        model = make_pipeline(**params).fit(x, y)
        seconds = perf_counter() - start
        joblib.dump(model, ART / f"xgb_{variant}_pipeline.joblib")
        metrics = evaluate_model(model, test[FEATURES], test.IsCanceled, f"xgb_{variant}")
        metrics.update(fit_seconds=seconds, validation_auc=roc_auc_score(
            val.IsCanceled, model.predict_proba(val[FEATURES])[:, 1]))
        (OUT / f"xgb_{variant}_metrics.json").write_text(json.dumps(metrics, indent=2))
        records.append({"Model": f"XGBoost ({variant})", **metrics,
                        "CV ROC-AUC mean": np.mean(values), "CV ROC-AUC std": np.std(values)})
    (OUT / "xgb_tuning_meta.json").write_text(json.dumps(meta, indent=2))
    pd.DataFrame(records).to_csv(OUT / "xgb_comparison.csv", index=False)
    print(records)


if __name__ == "__main__":
    main()
