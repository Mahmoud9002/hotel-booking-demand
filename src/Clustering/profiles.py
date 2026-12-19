"""Full-data diagnostics applied only after unsupervised model selection."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_groups(df, coords, ratios, title, dest):
    if not np.isfinite(coords).all():
        raise ValueError("Non-finite projected coordinates")
    groups = df.groupby("Cluster")
    fig, ax = plt.subplots(figsize=(9, 4.9), layout="constrained")
    for group, frame in groups:
        xy = coords[frame.index]
        ax.scatter(xy[:, 0], xy[:, 1], color=plt.get_cmap("tab10")(int(group)),
                   s=5, alpha=.5, linewidths=0, label=f"{group}  ({len(xy):,})")
    ax.set(title=f"{title} on H2 bookings", xlabel=f"PC 1 ({ratios[0]:.1%} of variance)",
           ylabel=f"PC 2 ({ratios[1]:.1%} of variance)")
    ax.legend(title="Group (bookings)", loc="center left", bbox_to_anchor=(1, .5),
              frameon=False, markerscale=3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(dest, dpi=160)
    plt.close(fig)


def profile_table(df):
    # ADR and cancellation outcomes are attached only for descriptive interpretation.
    columns = ["ADR", "LeadTime", "StaysInWeekNights", "StaysInWeekendNights",
               "Adults", "TotalOfSpecialRequests", "IsCanceled"]
    groups = df.groupby("Cluster")
    table = groups[columns].mean().round(2)
    table.insert(0, "BookingCount", groups.size())
    for col in ["MarketSegment", "Meal", "DepositType", "ReservedRoomType"]:
        top = groups[col].apply(lambda values: values.value_counts().idxmax())
        table[col] = top
        table[col + "Share"] = df[col].eq(df.Cluster.map(top)).groupby(df.Cluster).mean().round(4)
    return table
