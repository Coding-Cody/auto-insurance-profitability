"""Publish only descriptive group statistics for the portable vehicle explorer."""

import pandas as pd

INDICES = ["Theft", "Collision", "Comprehensive", "DCPD", "Accident benefits"]


def summarize(vehicles):
    parts = []
    for dim in ("Power", "Body"):
        grouped = vehicles.groupby(["Year", dim])[INDICES]
        counts = grouped.count()
        medians = grouped.median().where(counts >= 5)
        stats = medians.join(counts.add_suffix(" rows")).reset_index()
        parts.append(stats.rename(columns={dim: "Group"}).assign(Dimension=dim))
    return pd.concat(parts, ignore_index=True).dropna(subset=INDICES, how="all")


def save(vehicles):
    summarize(vehicles).to_csv(
        "artifacts/vehicle_summary.csv", index=False, float_format="%.2f"
    )


if __name__ == "__main__":
    save(pd.read_parquet("data/vehicles.parquet"))
