import json
from time import perf_counter
import sys
from pathlib import Path

import joblib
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

kmeans = KMeans(n_clusters=4, random_state=42)
fit_start = perf_counter()
labels = kmeans.fit_predict(X_pca)
fit_seconds = perf_counter() - fit_start

metrics = {
    "fit_seconds": fit_seconds, "prep_seconds": prep_seconds,
    "search_seconds": 0.0,
    "Model": "K-Means (Untuned + PCA)",
    "n_clusters": 4,
    "init": "k-means++",
    "n_init": "auto",
    "max_iter": 300,
    "PCA_Variance_Explained": round(pca_variance, 4),
    "Inertia": round(float(kmeans.inertia_), 2),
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
        "model": kmeans,
        "n_clusters": 4,
        "init": "k-means++",
        "n_init": "auto",
        "metrics": metrics,
    },
    artifact_dir / "kmeans_untuned_pipeline.joblib",
)

output_dir = PROJECT_DIR / "outputs" / "clustering"
output_dir.mkdir(parents=True, exist_ok=True)
(output_dir / "kmeans_untuned_metrics.json").write_text(
    json.dumps(metrics, indent=2), encoding="utf-8"
)
plot_groups(df, X_pca, pca.explained_variance_ratio_, metrics["Model"],
            output_dir / "kmeans_untuned_pca.png")
profiles.to_csv(output_dir / "kmeans_untuned_profiles.csv")

print("\nCluster Profiles:")
print(profiles)
