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
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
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
    # Dense output avoids pickling a script-local conversion function.
    prep.set_params(sparse_threshold=0)
    steps = [("preprocessor", prep)]
    if use_pca:
        steps.append(("pca", PCA(n_components=.95, svd_solver="covariance_eigh", random_state=SEED)))
    steps.append(("classifier", DecisionTreeClassifier(random_state=SEED)))
    return Pipeline(steps)


def main():
    ART.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    train, val, test = split(pd.read_csv(ROOT / "data/H2.csv"))
    x, y = train[FEATURES], train.IsCanceled
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    protocol = dict(cv=cv, scoring=["roc_auc", "f1"], n_jobs=2, error_score="raise")
    fits = []
    for use_pca, variant in [(False, "baseline"), (True, "pca")]:
        model = create_decision_tree_pipeline(use_pca)
        scores = cross_validate(model, x, y, **protocol)
        start = perf_counter()
        model.fit(x, y)
        fits.append((variant, model, perf_counter() - start, scores["test_roc_auc"].mean(),
                     scores["test_f1"].mean()))
    # Keep the team's 30 draws. Use the same primary selection metric for all classifiers.
    search = RandomizedSearchCV(create_decision_tree_pipeline(), GRID, n_iter=30,
                                random_state=SEED, refit="roc_auc", **protocol)
    start = perf_counter()
    search.fit(x, y)
    meta = dict(best_params=search.best_params_, search_seconds=perf_counter() - start,
                scoring="roc_auc", n_iter=search.n_iter, folds=cv.n_splits)
    fits.append(("tuned", search.best_estimator_, search.refit_time_, search.best_score_,
                 search.cv_results_["mean_test_f1"][search.best_index_]))
    pd.DataFrame(search.cv_results_).to_csv(OUT / "decision_tree_search.csv", index=False)
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    labels = {"baseline": "Decision Tree without PCA", "pca": "Decision Tree with PCA",
              "tuned": "Tuned Decision Tree"}
    for ax, (key, model, seconds, auc, f1) in zip(axes, fits):
        joblib.dump(model, ART / f"decision_tree_{key}.joblib")
        if key == "pca":
            pca = model["pca"]
            meta.update(components=int(pca.n_components_), input_dim=int(pca.n_features_in_),
                        variance=float(pca.explained_variance_ratio_.sum()))
        probabilities = model.predict_proba(test[FEATURES])[:, 1]
        # sklearn trees resolve ties in favour of class zero. Use native predictions for labels.
        pred = model.predict(test[FEATURES])
        precision, recall, score, _ = precision_recall_fscore_support(
            test.IsCanceled, pred, average="binary", zero_division=0)
        matrix = confusion_matrix(test.IsCanceled, pred)
        tn, fp, fn, tp = matrix.ravel()
        rows.append(dict(Model=labels[key], Accuracy=accuracy_score(test.IsCanceled, pred),
                         Precision=precision, Recall=recall, F1=score,
                         **{"ROC-AUC": roc_auc_score(test.IsCanceled, probabilities)}, CV_AUC=auc, CV_F1=f1,
                         validation_auc=roc_auc_score(val.IsCanceled, model.predict_proba(val[FEATURES])[:, 1]),
                         train_accuracy=model.score(x, y), fit_seconds=seconds,
                         TN=tn, FP=fp, FN=fn, TP=tp))
        ConfusionMatrixDisplay(matrix, display_labels=["Kept", "Canceled"]).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(labels[key], fontsize=10)
    fig.savefig(OUT / "decision_tree_confusion.png", dpi=160)
    plt.close(fig)
    (OUT / "decision_tree_meta.json").write_text(json.dumps(meta, indent=2))
    pd.DataFrame(rows).to_csv(OUT / "decision_tree_metrics.csv", index=False)
    print(meta, rows)


if __name__ == "__main__":
    main()
