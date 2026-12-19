import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_DIR / "outputs" / "clustering"

untuned = json.loads((OUTPUT_DIR / "kmeans_untuned_metrics.json").read_text(encoding="utf-8"))
tuned = json.loads((OUTPUT_DIR / "kmeans_tuned_metrics.json").read_text(encoding="utf-8"))

comparison_df = pd.DataFrame([untuned, tuned])
comparison_df.to_csv(OUTPUT_DIR / "kmeans_comparison.csv", index=False)
print(comparison_df.to_string(index=False))

metrics_to_plot = [
    ("Silhouette", "Silhouette Score (Higher is Better)"),
    ("Davies_Bouldin", "Davies-Bouldin Index (Lower is Better)"),
    ("Calinski_Harabasz", "Calinski-Harabasz Score (Higher is Better)"),
    ("Inertia", "Inertia (Lower is Better)"),
]

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
colors = ["#4C72B0", "#55A868"]
labels = ["Untuned + PCA", "Tuned + PCA"]

for ax, (col, title) in zip(axes.flatten(), metrics_to_plot):
    values = [untuned[col], tuned[col]]
    bars = ax.bar(labels, values, color=colors, width=0.5)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{val:,.4f}" if abs(val) < 100 else f"{val:,.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

plt.suptitle("K-Means Untuned vs Tuned (Both with 10D PCA)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "kmeans_comparison.png", dpi=150)
plt.close()
