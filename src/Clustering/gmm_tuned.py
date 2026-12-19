import json
from time import perf_counter
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

SRC_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from PreProcessing import make_preprocessor
from Clustering.profiles import profile_table, plot_groups

DROP_COLUMNS = [
    "IsCanceled", "Hotel", "ReservationStatus", "ReservationStatusDate",
    "Agent", "Country", "Company", "ADR", "AssignedRoomType", "ArrivalDateYear",
]

df = pd.read_csv(PROJECT_DIR / "data" / "H2.csv")
for col in df.select_dtypes(include=["object", "string"]).columns:
    df[col] = df[col].str.strip()

features = df.drop(columns=DROP_COLUMNS, errors="ignore")
numerical_columns = features.select_dtypes(include="number").columns.tolist()
categorical_columns = features.select_dtypes(exclude="number").columns.tolist()

start = perf_counter()
preprocessor = make_preprocessor(numerical_columns, categorical_columns)
X = preprocessor.fit_transform(features)
if hasattr(X, "toarray"):
    X = X.toarray()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=10, random_state=42)
X_pca = pca.fit_transform(X_scaled)
prep_seconds = perf_counter() - start
pca_variance = float(pca.explained_variance_ratio_.sum())
print(f"PCA Variance Explained (10 components): {pca_variance:.4f}")

search_start = perf_counter()
rng = np.random.default_rng(42)
sample_idx = rng.choice(len(X_pca), size=10000, replace=False)
X_sample = X_pca[sample_idx]

results = []
for cov in ["full", "tied", "diag", "spherical"]:
    for k in range(2, 9):
        candidate = GaussianMixture(
            n_components=k, covariance_type=cov, reg_covar=1e-5, random_state=42
        )
        sample_labels = candidate.fit_predict(X_sample)
        if len(set(sample_labels)) < 2:
            continue
        results.append({
            "n_components": k,
            "covariance_type": cov,
            "Silhouette": silhouette_score(X_sample, sample_labels),
            "BIC": candidate.bic(X_sample),
        })

results_df = pd.DataFrame(results)
best_row = results_df.loc[results_df["Silhouette"].idxmax()]
best_k = int(best_row["n_components"])
best_cov = str(best_row["covariance_type"])

search_seconds = perf_counter() - search_start
best_gmm = GaussianMixture(
    n_components=best_k,
    covariance_type=best_cov,
    n_init=5,
    reg_covar=1e-5,
    random_state=42,
)
fit_start = perf_counter()
labels = best_gmm.fit_predict(X_pca)
fit_seconds = perf_counter() - fit_start

metrics = {
    "fit_seconds": fit_seconds, "prep_seconds": prep_seconds,
    "search_seconds": search_seconds,
    "Model": "GMM (Tuned + PCA)",
    "n_components": best_k,
    "covariance_type": best_cov,
    "PCA_Variance_Explained": round(pca_variance, 4),
    "Silhouette": round(float(silhouette_score(X_pca, labels, sample_size=10000, random_state=42)), 4),
    "Davies_Bouldin": round(float(davies_bouldin_score(X_pca, labels)), 4),
    "Calinski_Harabasz": round(float(calinski_harabasz_score(X_pca, labels)), 2),
    "BIC": round(float(best_gmm.bic(X_pca)), 2),
    "AIC": round(float(best_gmm.aic(X_pca)), 2),
}

for key, val in metrics.items():
    print(f"{key}: {val}")

df["Cluster"] = labels
profiles = profile_table(df)

artifact_dir = PROJECT_DIR / "artifacts"
artifact_dir.mkdir(parents=True, exist_ok=True)
joblib.dump(
    {
        "preprocessor": preprocessor,
        "scaler": scaler,
        "pca": pca,
        "model": best_gmm,
        "n_components": best_k,
        "covariance_type": best_cov,
        "metrics": metrics,
    },
    artifact_dir / "gmm_tuned_pipeline.joblib",
)

output_dir = PROJECT_DIR / "outputs" / "clustering"
output_dir.mkdir(parents=True, exist_ok=True)
(output_dir / "gmm_tuned_metrics.json").write_text(
    json.dumps(metrics, indent=2), encoding="utf-8"
)
results_df.to_csv(output_dir / "gmm_tuned_search_results.csv", index=False)
plot_groups(df, X_pca, pca.explained_variance_ratio_, metrics["Model"],
            output_dir / "gmm_tuned_pca.png")
profiles.to_csv(output_dir / "gmm_tuned_profiles.csv")

plt.figure(figsize=(8, 5))
for cov, group in results_df.groupby("covariance_type"):
    plt.plot(group["n_components"], group["Silhouette"], marker="o", label=cov)
plt.title("GMM Tuning: Silhouette Score vs Number of Components")
plt.xlabel("Number of Components (k)")
plt.ylabel("Silhouette Score")
plt.legend(title="Covariance Type")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(output_dir / "gmm_tuned_silhouette.png", dpi=150)
plt.close()

print("\nCluster Profiles:")
print(profiles)
