"""Decision Tree at confirmation, with the same booking fields and folds as LR and XGBoost."""
import json
import sys
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import randint
from sklearn.decomposition import PCA
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, roc_auc_score
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
from src.Classification.booking import NUMERICAL, CATEGORICAL, FEATURES, SEED, split
from src.PreProcessing import make_preprocessor

ART = ROOT / "artifacts/classification"
OUT = ROOT / "outputs/classification"
GRID = {
    "classifier__criterion": ["gini", "entropy", "log_loss"],
    "classifier__max_depth": [5, 10, 15, 20, 25, 30, None],
    "classifier__min_samples_split": randint(2, 50),
    "classifier__min_samples_leaf": randint(1, 30),
    "classifier__max_features": [None, "sqrt", "log2"],
}


def create_decision_tree_pipeline(use_pca=False):
    prep = make_preprocessor(NUMERICAL, CATEGORICAL)
    # Use dense inputs for both trees so PCA can retain 95% of the variance.
    prep.set_params(sparse_threshold=0)
    steps = [("preprocessor", prep)]
    if use_pca:
        steps.append(("pca", PCA(n_components=0.95, svd_solver="covariance_eigh", random_state=SEED)))
    steps.append(("classifier", DecisionTreeClassifier(random_state=SEED)))
    return Pipeline(steps)


def evaluate_model(model, X_test, y_test, model_name, ax):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    matrix = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = matrix.ravel()

    display = ConfusionMatrixDisplay(matrix, display_labels=["Kept", "Canceled"])
    display.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(model_name, fontsize=10)

    return {
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    }


def main():
    ART.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    # Use the same confirmation fields and 70/15/15 split as the other classifiers.
    train, val, test = split(pd.read_csv(ROOT / "data/H2.csv"))
    X_train, y_train = train[FEATURES], train["IsCanceled"]
    X_val, y_val = val[FEATURES], val["IsCanceled"]
    X_test, y_test = test[FEATURES], test["IsCanceled"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = ["roc_auc", "f1"]

    # Compare the default tree with and without PCA on identical folds.
    decision_tree = create_decision_tree_pipeline(use_pca=False)
    decision_tree_pca = create_decision_tree_pipeline(use_pca=True)

    baseline_cv = cross_validate(
        decision_tree, X_train, y_train, cv=cv, scoring=scoring, n_jobs=2, error_score="raise"
    )
    pca_cv = cross_validate(
        decision_tree_pca, X_train, y_train, cv=cv, scoring=scoring, n_jobs=2, error_score="raise"
    )

    start = perf_counter()
    decision_tree.fit(X_train, y_train)
    baseline_seconds = perf_counter() - start

    start = perf_counter()
    decision_tree_pca.fit(X_train, y_train)
    pca_seconds = perf_counter() - start

    # Tune the original features. Choose by ROC-AUC and also report F1.
    random_search = RandomizedSearchCV(
        estimator=decision_tree,
        param_distributions=GRID,
        n_iter=30,
        cv=cv,
        scoring=scoring,
        refit="roc_auc",
        random_state=SEED,
        n_jobs=2,
        error_score="raise",
    )
    start = perf_counter()
    random_search.fit(X_train, y_train)
    search_seconds = perf_counter() - start
    best_tree = random_search.best_estimator_
    results = pd.DataFrame(random_search.cv_results_)
    results.to_csv(OUT / "decision_tree_search.csv", index=False)
    best_scores = results.loc[random_search.best_index_]
    print("Best parameters:", random_search.best_params_)

    # Evaluate the three fitted models after tuning is complete.
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    baseline_metrics = evaluate_model(
        decision_tree, X_test, y_test, "Decision Tree without PCA", axes[0]
    )
    pca_metrics = evaluate_model(
        decision_tree_pca, X_test, y_test, "Decision Tree with PCA", axes[1]
    )
    tuned_metrics = evaluate_model(
        best_tree, X_test, y_test, "Tuned Decision Tree", axes[2]
    )
    fig.savefig(OUT / "decision_tree_confusion.png", dpi=160)
    plt.close(fig)

    metrics_df = pd.DataFrame([baseline_metrics, pca_metrics, tuned_metrics])
    metrics_df["CV_AUC"] = [
        baseline_cv["test_roc_auc"].mean(),
        pca_cv["test_roc_auc"].mean(),
        best_scores["mean_test_roc_auc"],
    ]
    metrics_df["CV_F1"] = [
        baseline_cv["test_f1"].mean(),
        pca_cv["test_f1"].mean(),
        best_scores["mean_test_f1"],
    ]
    models = [decision_tree, decision_tree_pca, best_tree]
    metrics_df["validation_auc"] = [
        roc_auc_score(y_val, model.predict_proba(X_val)[:, 1]) for model in models
    ]
    metrics_df["train_accuracy"] = [model.score(X_train, y_train) for model in models]
    metrics_df["fit_seconds"] = [baseline_seconds, pca_seconds, random_search.refit_time_]
    # Keep the published table layout for the GUI and report.
    metrics_df = metrics_df[[
        "Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "CV_AUC", "CV_F1",
        "validation_auc", "train_accuracy", "fit_seconds", "TN", "FP", "FN", "TP",
    ]]
    metrics_df.to_csv(OUT / "decision_tree_metrics.csv", index=False)
    print(metrics_df.to_string(index=False))

    pca = decision_tree_pca.named_steps["pca"]
    meta = {
        "best_params": random_search.best_params_,
        "search_seconds": search_seconds,
        "scoring": random_search.refit,
        "n_iter": random_search.n_iter,
        "folds": cv.n_splits,
        "components": int(pca.n_components_),
        "input_dim": int(pca.n_features_in_),
        "variance": float(pca.explained_variance_ratio_.sum()),
    }
    (OUT / "decision_tree_meta.json").write_text(json.dumps(meta, indent=2))

    joblib.dump(decision_tree, ART / "decision_tree_baseline.joblib")
    joblib.dump(decision_tree_pca, ART / "decision_tree_pca.joblib")
    joblib.dump(best_tree, ART / "decision_tree_tuned.joblib")


if __name__ == "__main__":
    main()
