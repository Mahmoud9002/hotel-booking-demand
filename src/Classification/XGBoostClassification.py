import optuna
import joblib
import json
import os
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
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


def make_pipeline(**dynamic_params):
    params = dict(
        tree_method="hist",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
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

    #Make Plots
    if save_figures:
        os.makedirs("outputs", exist_ok=True)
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
        fig.savefig(f"outputs/{name}_confusion_matrix.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5, 4))
        RocCurveDisplay.from_estimator(model, x_test, y_test, ax=ax)
        ax.set_title(f"{name} — ROC (AUC={metrics['roc_auc']:.4f})")
        fig.tight_layout()
        fig.savefig(f"outputs/{name}_roc_curve.png", dpi=150)
        plt.close(fig)

    return metrics
    
def print_metrics(name, metrics, cv_mean = None, cv_std = None):
    if cv_mean is not None and cv_std is not None:
        cv = f"  CV ROC-AUC={cv_mean:.4f} ± {cv_std:.4f}"
    elif cv_mean is not None:
        cv = f"  CV ROC-AUC={cv_mean:.4f}"
    else:
        cv = ""
    print(f"{name} accuracy: {metrics['accuracy']}")
    print(f"{name} precision: {metrics['precision']}")
    print(f"{name} recall: {metrics['recall']}")
    print(f"{name} f1_score: {metrics['f1']}")
    print(f"{name} auc: {metrics['roc_auc']}")
    print(f"{name} pr_auc: {metrics['pr_auc']}")
    print(cv)

df = pd.read_csv("data/H2.csv")



DROP_COLS = [
    "IsCanceled", "ReservationStatus", "ReservationStatusDate",
    "AssignedRoomType", "BookingChanges", "DaysInWaitingList", "CustomerType",
]

NUMERICAL = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth", "StaysInWeekendNights", "StaysInWeekNights",
    "Adults", "Children", "Babies", "PreviousCancellations",
    "PreviousBookingsNotCanceled", "ADR", "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]

CATEGORICAL = [
    "ArrivalDateMonth", "Meal", "Country", "MarketSegment",
    "DistributionChannel", "IsRepeatedGuest", "ReservedRoomType",
    "DepositType", "Agent", "Company",
]

x = df.drop(columns = DROP_COLS)
y = df["IsCanceled"].astype(int)

x_train, x_temp, y_train, y_temp = train_test_split(
    x, y, test_size=0.30, stratify=y, random_state=42)

x_val, x_test, y_val, y_test = train_test_split(
    x_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

xgb_untuned = make_pipeline(n_estimators=300, learning_rate=0.1, max_depth=6)

untuned_cv = cross_val_score(xgb_untuned, x_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)

xgb_untuned.fit(x_train, y_train)

untuned_metrics = evaluate_model(xgb_untuned, x_test, y_test, "xgb_untuned")

print_metrics("untuned", untuned_metrics, float(untuned_cv.mean()), float(untuned_cv.std()))
print(f"")
#######################################################################################
def objective(trial):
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

    xgb_tuned = make_pipeline(**params)
    return cross_val_score(
        xgb_tuned, x_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1).mean()

optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=40, show_progress_bar=True)

print(f"Best CV ROC-AUC: {study.best_value:.4f}")
print(f"Best params: {study.best_params}")

xgb_tuned = make_pipeline(**study.best_params)
xgb_tuned.fit(x_train, y_train)

tuned_metrics = evaluate_model(xgb_tuned, x_test, y_test, "xgb_tuned")
print_metrics("tuned", tuned_metrics, study.best_value)

# ---- ARTIFACTS: fitted pipelines the app loads at inference time ----
# These are gitignored and excluded from the submitted ZIP (regenerated locally).
joblib.dump(xgb_untuned, f"artifacts/xgb_untuned_pipeline.joblib")
joblib.dump(xgb_tuned,   f"artifacts/xgb_tuned_pipeline.joblib")

# ---- OUTPUTS: numbers for the report ----
with open(f"outputs/xgb_untuned_metrics.json", "w") as f:
    json.dump(untuned_metrics, f, indent=2)

with open(f"outputs/xgb_tuned_metrics.json", "w") as f:
    json.dump(tuned_metrics, f, indent=2)

with open(f"outputs/xgb_tuning_meta.json", "w") as f:
    json.dump({
        "best_params": study.best_params,
        "best_cv_roc_auc": float(study.best_value),
        "n_trials": len(study.trials),
        "untuned_cv_roc_auc_mean": float(untuned_cv.mean()),
        "untuned_cv_roc_auc_std":  float(untuned_cv.std()),
    }, f, indent=2)

# ---- comparison table (the XGBoost rows of your full report table) ----
comparison = pd.DataFrame([
    {"Model": "XGBoost (untuned)",
     **{k: round(untuned_metrics[k], 4)
        for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]},
     "CV ROC-AUC mean": round(float(untuned_cv.mean()), 4),
     "CV ROC-AUC std":  round(float(untuned_cv.std()), 4)},
    {"Model": "XGBoost (tuned)",
     **{k: round(tuned_metrics[k], 4)
        for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]},
     "CV ROC-AUC mean": round(float(study.best_value), 4),
     "CV ROC-AUC std":  None},
])
comparison.to_csv(f"outputs/xgb_comparison.csv", index=False)

print(f"\nArtifacts -> artifacts/  (joblib, gitignored)")
print(f"Outputs   -> outputs/  (json/csv)")
print(f"Figures   -> artifacts/  (png)")