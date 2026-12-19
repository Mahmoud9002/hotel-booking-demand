from pathlib import Path
import sys
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = BASE_DIR / "data" / "H2.csv"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.PreProcessing import make_preprocessor
OUTPUT_PATH = BASE_DIR / "outputs" /"clustering" / "kmeans_simple_untuned_profiles.csv"

df = pd.read_csv(DATA_PATH)
for col in df.select_dtypes(include=["object", "string"]).columns:
    df[col] = df[col].str.strip()

numerical_columns = [
    "LeadTime", "StaysInWeekendNights", "StaysInWeekNights",
    "Adults", "Children", "Babies", "ADR",
    "PreviousCancellations", "PreviousBookingsNotCanceled",
    "BookingChanges", "DaysInWaitingList",
    "RequiredCarParkingSpaces", "TotalOfSpecialRequests", "IsRepeatedGuest",
]
one_hot_columns = [
    "MarketSegment", "DistributionChannel",
    "DepositType", "CustomerType", "Meal",
]

X = df[numerical_columns + one_hot_columns]

preprocessor = make_preprocessor(numerical_columns, one_hot_columns)
X_processed = preprocessor.fit_transform(X)
if hasattr(X_processed, "toarray"):
    X_processed = X_processed.toarray()

model = KMeans(n_clusters=4, random_state=42)
labels = model.fit_predict(X_processed)

silhouette = silhouette_score(X_processed, labels, sample_size=10000, random_state=42)
davies_bouldin = davies_bouldin_score(X_processed, labels)
calinski_harabasz = calinski_harabasz_score(X_processed, labels)

print(f"Inertia:            {model.inertia_:.2f}")
print(f"Silhouette Score:   {silhouette:.4f}")
print(f"Davies-Bouldin:     {davies_bouldin:.4f}")
print(f"Calinski-Harabasz:  {calinski_harabasz:.2f}")

df["Cluster"] = labels
profile_cols = [
    "ADR", "LeadTime", "StaysInWeekNights", "StaysInWeekendNights",
    "Adults", "TotalOfSpecialRequests", "IsCanceled",
]
profiles = df.groupby("Cluster")[profile_cols].mean().round(2)
profiles.insert(0, "BookingCount", df["Cluster"].value_counts().sort_index())

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
profiles.to_csv(OUTPUT_PATH)

print("\nCluster Profiles:")
print(profiles)
