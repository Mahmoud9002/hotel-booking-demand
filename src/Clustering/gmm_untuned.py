import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture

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

gmm = GaussianMixture(n_components=4, random_state=42)
labels = gmm.fit_predict(X)

silhouette = silhouette_score(X, labels, sample_size=10000, random_state=42)
davies_bouldin = davies_bouldin_score(X, labels)
calinski_harabasz = calinski_harabasz_score(X, labels)
bic = gmm.bic(X)

print(f"Silhouette Score:   {silhouette:.4f}")
print(f"Davies-Bouldin:     {davies_bouldin:.4f}")
print(f"Calinski-Harabasz:  {calinski_harabasz:.2f}")
print(f"BIC:                {bic:.2f}")

df["Cluster"] = labels
profile_cols = [
    "ADR", "LeadTime", "StaysInWeekNights", "StaysInWeekendNights",
    "Adults", "TotalOfSpecialRequests", "IsCanceled",
]
profiles = df.groupby("Cluster")[profile_cols].mean().round(2)
profiles.insert(0, "BookingCount", df["Cluster"].value_counts().sort_index())

output_path = PROJECT_DIR / "outputs" / "gmm_untuned_profiles.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)
profiles.to_csv(output_path)

print("\nCluster Profiles:")
print(profiles)
