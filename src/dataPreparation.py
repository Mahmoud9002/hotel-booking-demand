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

    # Inspect the original fields, including padded NULL strings.
    print(df.shape)
    print(df.head())
    df.info()
    card_table = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "unique": df.nunique(),
        "missing": df.isna().sum(),
        "missing_pct": df.isna().mean() * 100,
    })
    text = df.select_dtypes(exclude="number").copy()
    for column in text.columns:
        text[column] = text[column].str.strip()
    card_table["literal_NULL"] = text.eq("NULL").sum().reindex(df.columns, fill_value=0)
    card_table.to_csv(OUT / "fields.csv", index_label="field")
    print(card_table.to_string())

    # Count potential outliers for each numeric field without removing bookings.
    numeric = df.select_dtypes(include="number")
    summary = numeric.describe().T
    summary["skew"] = numeric.skew()
    summary["low"] = 0.0
    summary["high"] = 0.0
    summary["flagged"] = 0
    for column in numeric.columns:
        Q1 = summary.loc[column, "25%"]
        Q3 = summary.loc[column, "75%"]
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = (df[column] < lower_bound) | (df[column] > upper_bound)
        summary.loc[column, "low"] = lower_bound
        summary.loc[column, "high"] = upper_bound
        summary.loc[column, "flagged"] = outliers.sum()
    summary.to_csv(OUT / "ranges.csv", index_label="field")
    print(summary.to_string())

    nights = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    guests = df[["Adults", "Children", "Babies"]].sum(axis=1, min_count=3)
    audit = {
        "bookings": len(df),
        "fields": len(df.columns),
        "duplicates": int(df.duplicated().sum()),
        "zero_guests": int((guests == 0).sum()),
        "zero_nights": int((nights == 0).sum()),
        "nonpositive_rate": int((df["ADR"] <= 0).sum()),
        "cancellations": int(df["IsCanceled"].sum()),
    }
    (OUT / "quality.json").write_text(json.dumps(audit, indent=2))
    print(audit)
    plot_distributions(df, text, summary)


def plot_distributions(df, text, summary):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), layout="constrained")
    for ax, values, label, bins in [
        (axes[0, 0], df["LeadTime"], "Lead time (days)", 60),
        (axes[0, 1], df["ADR"], "Nightly rate (EUR)", 200),
    ]:
        ax.hist(values, bins=bins, color="#157967")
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
