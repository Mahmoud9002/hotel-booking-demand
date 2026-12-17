import sys
from pathlib import Path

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

preprocessor = make_preprocessor(numerical_columns, categorical_columns)
X = preprocessor.fit_transform(features)
if hasattr(X, "toarray"):
    X = X.toarray()

X_scaled = StandardScaler().fit_transform(X)
X_pca = PCA(n_components=10, random_state=42).fit_transform(X_scaled)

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

best_gmm = GaussianMixture(
    n_components=best_k,
    covariance_type=best_cov,
    n_init=5,
    reg_covar=1e-5,
    random_state=42,
)
labels = best_gmm.fit_predict(X_pca)

silhouette = silhouette_score(X_pca, labels, sample_size=10000, random_state=42)
davies_bouldin = davies_bouldin_score(X_pca, labels)
calinski_harabasz = calinski_harabasz_score(X_pca, labels)
bic = best_gmm.bic(X_pca)

print(f"Best n_components:    {best_k}")
print(f"Best covariance_type: {best_cov}")
print(f"Silhouette Score:     {silhouette:.4f}")
print(f"Davies-Bouldin:       {davies_bouldin:.4f}")
print(f"Calinski-Harabasz:    {calinski_harabasz:.2f}")
print(f"BIC:                  {bic:.2f}")

df["Cluster"] = labels
profile_cols = [
    "ADR", "LeadTime", "StaysInWeekNights", "StaysInWeekendNights",
    "Adults", "TotalOfSpecialRequests", "IsCanceled",
]
profiles = df.groupby("Cluster")[profile_cols].mean().round(2)
profiles.insert(0, "BookingCount", df["Cluster"].value_counts().sort_index())

output_dir = PROJECT_DIR / "outputs"
output_dir.mkdir(parents=True, exist_ok=True)
results_df.to_csv(output_dir / "gmm_tuned_search_results.csv", index=False)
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
