import json
from time import perf_counter
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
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
for init in ["k-means++", "random"]:
    for n_init in [10, 20]:
        for k in range(2, 11):
            candidate = KMeans(
                n_clusters=k,
                init=init,
                n_init=n_init,
                max_iter=500,
                random_state=42,
            )
            sample_labels = candidate.fit_predict(X_sample)
            counts = np.bincount(sample_labels, minlength=k)
            min_share = float(counts.min() / len(sample_labels))
            results.append({
                "n_clusters": k,
                "init": init,
                "n_init": n_init,
                "Inertia": round(float(candidate.inertia_), 2),
                "Silhouette": round(float(silhouette_score(X_sample, sample_labels)), 4),
                "Davies_Bouldin": round(float(davies_bouldin_score(X_sample, sample_labels)), 4),
                "MinClusterShare": round(min_share, 4),
                "Eligible": bool(min_share >= 0.01),
            })

results_df = pd.DataFrame(results)
eligible_df = results_df[results_df["Eligible"]]
if eligible_df.empty:
    print("WARNING: No candidate passed the 1% minimum cluster-size guard; falling back to all candidates.")
    selection_df = results_df
else:
    selection_df = eligible_df

best_row = selection_df.loc[selection_df["Silhouette"].idxmax()]
best_k = int(best_row["n_clusters"])
best_init = str(best_row["init"])
best_n_init = int(best_row["n_init"])

search_seconds = perf_counter() - search_start
best_kmeans = KMeans(
    n_clusters=best_k,
    init=best_init,
    n_init=best_n_init,
    max_iter=500,
    random_state=42,
)
fit_start = perf_counter()
labels = best_kmeans.fit_predict(X_pca)
fit_seconds = perf_counter() - fit_start

metrics = {
    "fit_seconds": fit_seconds, "prep_seconds": prep_seconds,
    "search_seconds": search_seconds,
    "Model": "K-Means (Tuned + PCA)",
    "n_clusters": best_k,
    "init": best_init,
    "n_init": best_n_init,
    "max_iter": 500,
    "PCA_Variance_Explained": round(pca_variance, 4),
    "Inertia": round(float(best_kmeans.inertia_), 2),
    "Silhouette": round(float(silhouette_score(X_pca, labels, sample_size=10000, random_state=42)), 4),
    "Davies_Bouldin": round(float(davies_bouldin_score(X_pca, labels)), 4),
    "Calinski_Harabasz": round(float(calinski_harabasz_score(X_pca, labels)), 2),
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
        "model": best_kmeans,
        "n_clusters": best_k,
        "init": best_init,
        "n_init": best_n_init,
        "metrics": metrics,
    },
    artifact_dir / "kmeans_tuned_pipeline.joblib",
)

output_dir = PROJECT_DIR / "outputs" / "clustering"
output_dir.mkdir(parents=True, exist_ok=True)
(output_dir / "kmeans_tuned_metrics.json").write_text(
    json.dumps(metrics, indent=2), encoding="utf-8"
)
results_df.to_csv(output_dir / "kmeans_tuned_search_results.csv", index=False)
plot_groups(df, X_pca, pca.explained_variance_ratio_, metrics["Model"],
            output_dir / "kmeans_tuned_pca.png")
profiles.to_csv(output_dir / "kmeans_tuned_profiles.csv")

curve_df = results_df[
    (results_df["init"] == best_init) & (results_df["n_init"] == best_n_init)
].sort_values("n_clusters")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
ax1.plot(curve_df["n_clusters"], curve_df["Inertia"], marker="o", color="#4C72B0")
ax1.axvline(x=best_k, color="#C44E52", linestyle="--", label=f"Best k = {best_k}")
ax1.set_title(f"Elbow Curve (init={best_init}, n_init={best_n_init})")
ax1.set_xlabel("Number of Clusters (k)")
ax1.set_ylabel("Inertia (Sample)")
ax1.set_xticks(curve_df["n_clusters"])
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(curve_df["n_clusters"], curve_df["Silhouette"], marker="o", color="#55A868")
ax2.axvline(x=best_k, color="#C44E52", linestyle="--", label=f"Best k = {best_k}")
ax2.set_title(f"Silhouette Score (init={best_init}, n_init={best_n_init})")
ax2.set_xlabel("Number of Clusters (k)")
ax2.set_ylabel("Silhouette Score (Sample)")
ax2.set_xticks(curve_df["n_clusters"])
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.suptitle("K-Means Tuning on 10D PCA (Random 10k Sample)", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(output_dir / "silhouette_scores_plot.png", dpi=150)
plt.close()

print("\nCluster Profiles:")
print(profiles)
