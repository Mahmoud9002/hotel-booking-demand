"""Phase 2 cancellation experiments. Run python -m src.Classification.logistic_regression."""
import hashlib
import json
import sys
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
from src.PreProcessing import make_preprocessor
from src.Classification.booking import CATEGORICAL, FEATURES, NUMERICAL, SEED, split

DATA = ROOT / "data/H2.csv"
OUT = ROOT / "outputs/classification"
ART = ROOT / "artifacts/classification"
GRID = {"classifier__C": [.01, .1, 1., 10.], "classifier__class_weight": [None, "balanced"]}
VIEWS = ("Original", "PCA", "LDA")


def pipeline(view, memory=None):
    prep = make_preprocessor(NUMERICAL, CATEGORICAL)
    # Keep sparse encoded inputs when no dense projection is required.
    if view != "Original":
        prep.set_params(sparse_threshold=0)
    projection = {"Original": "passthrough",
                  "PCA": PCA(n_components=.95, svd_solver="covariance_eigh"),
                  "LDA": LinearDiscriminantAnalysis(n_components=1)}[view]
    return Pipeline([
        ("preprocessor", prep), ("scale", StandardScaler(with_mean=False)),
        ("projection", projection),
        ("classifier", LogisticRegression(max_iter=3000, random_state=SEED)),
    ], memory=memory)


def measure(y, prob):
    if not np.isfinite(prob).all() or not ((0 <= prob) & (prob <= 1)).all():
        raise ValueError("Invalid probabilities")
    label = (prob >= .5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, label, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y, label),
                precision=precision_score(y, label, zero_division=0),
                recall=recall_score(y, label, zero_division=0),
                f1=f1_score(y, label, zero_division=0),
                roc_auc=roc_auc_score(y, prob), average_precision=average_precision_score(y, prob),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def audit_projection(model, frame):
    """Independently check the fitted coordinates and linear decision on training rows."""
    from scipy.special import expit
    scaled = model[:2].transform(frame)
    transform = model["projection"]
    if isinstance(transform, PCA):
        center, basis = transform.mean_, transform.components_.T
    elif isinstance(transform, LinearDiscriminantAnalysis):
        center, basis = transform.xbar_, transform.scalings_[:, :1]
    else:
        center = basis = None
    if basis is not None:
        coords = np.einsum("ij,jk->ik", scaled-center, basis, optimize=False)
        np.testing.assert_allclose(model[:-1].transform(frame), coords, atol=1e-7)
    else:
        coords = scaled.toarray() if hasattr(scaled, "toarray") else scaled
    classifier = model["classifier"]
    raw = np.einsum("ij,j->i", coords, classifier.coef_[0]) + classifier.intercept_[0]
    np.testing.assert_allclose(expit(raw), model.predict_proba(frame)[:, 1], atol=1e-7)


def train_view(view, train, validation, folds, records, grid_rows, models):
    X, y = train[FEATURES], train.IsCanceled
    start = perf_counter()
    with TemporaryDirectory(prefix="h2-logistic-") as cache:
        # Pipeline caching reuses a transform only for identical fold inputs and labels.
        search = GridSearchCV(pipeline(view, cache), GRID, scoring="roc_auc", cv=folds,
                              refit=False, error_score="raise", n_jobs=1)
        search.fit(X, y)
    results = search.cv_results_
    seconds = perf_counter()-start
    for j, cfg in enumerate(results["params"]):
        grid_rows.append(dict(view=view, C=cfg["classifier__C"],
            weight=cfg["classifier__class_weight"] or "none", selected=j==search.best_index_,
            cv_auc=results["mean_test_score"][j], std=results["std_test_score"][j],
            **{f"fold_{i+1}": results[f"split{i}_test_score"][j] for i in range(len(folds))}))
    baseline = results["params"].index({"classifier__C": 1., "classifier__class_weight": None})
    for kind, index in [("Baseline", baseline), ("Tuned", search.best_index_)]:
        params = results["params"][index]
        name = f"{view}_{kind}".lower()
        start = perf_counter()
        model = pipeline(view).set_params(**params).fit(X, y)
        fit_time = perf_counter()-start
        audit_projection(model, X.iloc[:256])
        joblib.dump(model, ART / f"{name}.joblib")
        models[name] = joblib.load(ART / f"{name}.joblib")
        tr = measure(y, model.predict_proba(X)[:,1])
        val = measure(validation.IsCanceled, models[name].predict_proba(validation[FEATURES])[:,1])
        row = dict(model=name, view=view, variant=kind, C=params["classifier__C"],
                   weight=params["classifier__class_weight"] or "none",
                   input_dim=model["scale"].n_features_in_, components=model["classifier"].n_features_in_,
                   fit_seconds=fit_time, search_seconds=seconds if kind=="Tuned" else 0.,
                   cv_auc=results["mean_test_score"][index], cv_sd=results["std_test_score"][index],
                   train_auc=tr["roc_auc"], gap_auc=tr["roc_auc"]-val["roc_auc"],
                   **{"validation_"+k:v for k,v in val.items()})
        records.append(row)
        print(name, "CV", round(row["cv_auc"],5), "validation", round(val["roc_auc"],5), flush=True)


def chart(records, y, predictions):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.8))
    fig.suptitle("Logistic Regression    /    Cancellation decisions on the test split", fontsize=16)
    for ax, row in zip(axes.T.flat, records):
        cm = np.array([[row["test_tn"],row["test_fp"]],[row["test_fn"],row["test_tp"]]])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=len(y)*.6)
        for (i,j),v in np.ndenumerate(cm):
            ax.text(j,i,f"{v:,}",ha="center",va="center",color="white" if v>len(y)*.3 else "#123c45")
        ax.set_xticks([0,1],["Kept","Canceled"])
        ax.set_yticks([0,1],["Kept","Canceled"])
        ax.set_title(row["view"]+" · "+row["variant"])
        ax.set_ylabel("Actual")
        ax.set_xlabel("Predicted")
    fig.tight_layout()
    fig.savefig(OUT/"logistic_confusion.png",dpi=155)
    plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(11,4.6))
    for view,color in zip(VIEWS,["#12635b","#a0471d","#485cab"]):
        for row in [r for r in records if r["view"]==view]:
            x,z,_ = roc_curve(y,predictions[row["model"]])
            ax=axes[int(row["variant"]=="Tuned")]
            ax.plot(x,z,color=color,label=f"{view}   {row['test_roc_auc']:.4f}")
            ax.set_title(row["variant"])
    for ax in axes:
        ax.plot([0,1],[0,1],ls="--",color="grey",alpha=.6)
        ax.set(xlabel="False positive rate",ylabel="True positive rate")
        ax.legend(loc="lower right")
    fig.suptitle("Cancellation ROC curves on the test split")
    fig.tight_layout()
    fig.savefig(OUT/"logistic_roc.png",dpi=155)
    plt.close(fig)


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    ART.mkdir(exist_ok=True, parents=True)
    data = pd.read_csv(DATA)
    train, validation, test = split(data)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(train,train.IsCanceled))
    records, candidates, models = [], [], {}
    for view in VIEWS:
        train_view(view,train,validation,folds,records,candidates,models)
    pd.DataFrame(candidates).to_csv(OUT/"logistic_grid.csv",index=False)
    # Freeze all choices and the family winner before accessing any test outcomes.
    winner = max(records, key=lambda row: row["cv_auc"])["model"]
    joblib.dump(models[winner], ART/"logistic_regression_pipeline.joblib")
    ratios = models["pca_tuned"]["projection"].explained_variance_ratio_
    profile = pd.util.hash_pandas_object(data[FEATURES],index=False)
    unseen = ~profile.loc[test.index].isin(profile.loc[train.index]).to_numpy()
    meta = dict(selected=winner, selection="highest mean training CV ROC-AUC, first on ties",
                threshold=.5, seed=SEED, source_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
                features=FEATURES, n_train=len(train), n_validation=len(validation), n_test=len(test),
                n_test_unseen=int(unseen.sum()), pca_retained=float(ratios.sum()),
                pca_components=len(ratios), pca_ratios=ratios.tolist(),
                grid=GRID, fold_count=len(folds))
    pred = {}
    for row in records:
        key = row["model"]
        prob = models[key].predict_proba(test[FEATURES])[:,1]
        pred[key] = prob
        row.update({"test_"+k:v for k,v in measure(test.IsCanceled,prob).items()})
        row["unseen_auc"] = measure(test.IsCanceled.to_numpy()[unseen],prob[unseen])["roc_auc"]
        row["selected"] = key == winner
    pd.DataFrame(records).to_csv(OUT/"logistic_regression_metrics.csv",index=False)
    chart(records, test.IsCanceled, pred)
    return meta


if __name__ == "__main__":
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("error",ConvergenceWarning)
        warnings.simplefilter("once",RuntimeWarning)
        report = run()
    report["warnings"] = sorted(set(str(w.message) for w in caught))
    (OUT/"logistic_experiment.json").write_text(json.dumps(report,indent=2))
    print("Selected",report["selected"],"Warnings",report["warnings"][:5])
