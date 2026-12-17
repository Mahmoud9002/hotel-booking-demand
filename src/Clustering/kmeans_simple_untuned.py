from pathlib import Path
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from PreProcessing import make_preprocessor


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "H2.csv"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "kmeans_simple_untuned_profiles.csv"

df = pd.read_csv(DATA_PATH)
for col in df.select_dtypes(include=["object", "string"]).columns:
    df[col] = df[col].str.strip()

numerical_columns = [
    "LeadTime", "StaysInWeekendNights", "StaysInWeekNights",
    "Adults", "Children", "Babies", "ADR",
    "PreviousCancellations", "PreviousBookingsNotCanceled",
    "BookingChanges", "DaysInWaitingList",
    "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
]
one_hot_columns = [
    "MarketSegment", "DistributionChannel",
    "DepositType", "CustomerType", "Meal",
]
binary_columns = ["IsRepeatedGuest"]

X = df[numerical_columns + one_hot_columns + binary_columns]

preprocessor = make_preprocessor(numerical_columns, one_hot_columns, binary_columns)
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
