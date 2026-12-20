"""Saved baseline and tuned estimators for the Forecast page."""
import math

import joblib
import pandas as pd

from src.Clustering.agglomerative.core import features
from .models import ART, OUT

# Order also sets the initial model on the original forecast ticket.
TASKS = {
    "regression": {"forest": "Random Forest", "linear": "Linear Regression", "tree_rate": "Decision Tree"},
    "classification": {"xgb": "XGBoost", "logistic": "Logistic Regression", "tree_risk": "Decision Tree"},
    "clustering": {"ward": "Agglomerative", "kmeans": "K-Means", "gmm": "GMM"},
}

# Some training scripts call the baseline "untuned".
FILES = {
    "forest": "regression/regression_{variant}",
    "linear": "regression/linear_regression_{variant}",
    "tree_rate": "regression/decision_tree_{variant}",
    "xgb": "xgb_{stage}_pipeline",
    "logistic": "classification/original_{variant}",
    "tree_risk": "classification/decision_tree_{variant}",
    "ward": "agglomerative/{stage}",
    "kmeans": "kmeans_{stage}_pipeline",
    "gmm": "gmm_{stage}_pipeline",
}


def load_models(forest, classifier, segment_names):
    """Reuse the two default pipelines. An untrained option stays unavailable."""
    models = {"forest_tuned": forest, "xgb_tuned": classifier}
    profiles = {}
    for variant, stage in (("baseline", "untuned"), ("tuned", "tuned")):
        for name, pattern in FILES.items():
            key = f"{name}_{variant}"
            path = ART / (pattern.format(variant=variant, stage=stage) + ".joblib")
            if key in models or not path.is_file():
                continue
            model = joblib.load(path)
            if name == "ward":
                table = pd.read_csv(OUT / "agglomerative/profiles.csv")
                table = table[table.model == stage.title()].set_index("group")
                count = model["cluster"].n_clusters
            elif name in ("kmeans", "gmm"):
                table = pd.read_csv(OUT / "clustering" / f"{name}_{stage}_profiles.csv").set_index("Cluster")
                count = model["n_clusters" if name == "kmeans" else "n_components"]
            else:
                models[key] = model
                continue
            if set(table.index) != set(range(count)):
                raise ValueError(f"Cluster profiles do not match {key}. Check the training outputs.")
            profiles[key] = {
                i: segment_names[i] if key == "ward_tuned" else
                f"{r.MarketSegment} · room {r.ReservedRoomType} · {r.Meal}"
                for i, r in table.iterrows()
            }
            models[key] = model
    return models, profiles


def match_group(name, model, booking):
    if name == "ward":
        # The same frozen, size-aware Ward cost used for validation.
        x = booking[model.feature_names_in_]
        z = model[:-1].transform(x)
        model.audit_projection(x, z)
        return int(model["cluster"].attach(z)[0])

    prep = model["preprocessor"]
    encoded = prep.transform(booking[prep.feature_names_in_])
    if hasattr(encoded, "toarray"):
        encoded = encoded.toarray()
    z = model["pca"].transform(model["scaler"].transform(encoded))
    return int(model["model"].predict(z)[0])


def predict_booking(row, models, profiles):
    # The supervised fits used padded CSV strings. Only clustering stripped them.
    raw = pd.DataFrame([row])
    cleaned = features(raw)
    results = {}
    for task, names in TASKS.items():
        for name in names:
            for variant in ("baseline", "tuned"):
                key = f"{name}_{variant}"
                if key not in models:
                    continue
                model = models[key]
                if task == "regression":
                    rate = float(model.predict(raw[model.feature_names_in_])[0])
                    if not math.isfinite(rate):
                        raise ValueError(f"Invalid rate from {key}.")
                    results[key] = {"rate": round(rate, 2)}
                elif task == "classification":
                    risk = float(model.predict_proba(raw[model.feature_names_in_])[0, 1])
                    if not 0 <= risk <= 1:
                        raise ValueError(f"Invalid risk from {key}.")
                    results[key] = {"risk": risk, "canceled": risk >= .5}
                else:
                    group = match_group(name, model, cleaned)
                    results[key] = {"group": group, "count": len(profiles[key]),
                                    "description": profiles[key][group]}
    # Retain the original API fields for callers that use the team defaults.
    return {**results["forest_tuned"], **results["xgb_tuned"], "results": results}
