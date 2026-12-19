"""Descriptive audit of the original H2 rows. No learned transforms or row removal."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/eda"


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    df = pd.read_csv(ROOT / "data/H2.csv")
    stats = pd.DataFrame({"dtype": df.dtypes.astype(str), "unique": df.nunique(),
                          "missing": df.isna().sum(), "missing_pct": df.isna().mean() * 100})
    text = df.select_dtypes(exclude="number").apply(lambda c: c.str.strip())
    stats["literal_NULL"] = text.eq("NULL").sum().reindex(df.columns, fill_value=0)
    stats.to_csv(OUT / "fields.csv", index_label="field")
    numeric = df.select_dtypes(include="number")
    summary = numeric.describe().T
    summary["skew"] = numeric.skew()
    span = summary["75%"] - summary["25%"]
    summary["low"] = summary["25%"] - 1.5 * span
    summary["high"] = summary["75%"] + 1.5 * span
    summary["flagged"] = ((numeric < summary.low) | (numeric > summary.high)).sum()
    summary.to_csv(OUT / "ranges.csv", index_label="field")
    nights = df.StaysInWeekendNights + df.StaysInWeekNights
    guests = df[["Adults", "Children", "Babies"]].sum(axis=1, min_count=3)
    audit = dict(bookings=len(df), fields=len(df.columns), duplicates=int(df.duplicated().sum()),
                 zero_guests=int(guests.eq(0).sum()), zero_nights=int(nights.eq(0).sum()),
                 nonpositive_rate=int(df.ADR.le(0).sum()), cancellations=int(df.IsCanceled.sum()))
    (OUT / "quality.json").write_text(json.dumps(audit, indent=2))
    print(audit)
    print(stats.to_string(), summary.to_string(), sep="\n")
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), layout="constrained")
    for ax, values, label in zip(axes[0], [df.LeadTime, df.ADR], ["Lead time (days)", "Nightly rate (EUR)"]):
        ax.hist(values, bins=60 if label.startswith("Lead") else 200, color="#157967")
        ax.axvline(values.median(), color="#cd512c", label=f"Median {values.median():g}")
        ax.set(yscale="log", xlabel=label, ylabel="Bookings (log scale)")
        ax.legend(frameon=False)
    tab = pd.crosstab(text.MarketSegment, df.IsCanceled).sort_values(0)
    tab.columns = ["Kept", "Canceled"]
    tab.plot.barh(stacked=True, ax=axes[1, 0], color=["#214469", "#ef946b"])
    axes[1, 0].set(xlabel="Bookings by market segment", ylabel="")
    axes[1, 0].legend(frameon=False)
    fields = ["LeadTime", "ADR", "BookingChanges", "TotalOfSpecialRequests", "PreviousCancellations"]
    flags = summary.loc[fields, "flagged"].sort_values()
    axes[1, 1].barh(flags.index, flags, color="#214469")
    axes[1, 1].set(xlabel="Rows outside 1.5 IQR fences")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "distributions.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
