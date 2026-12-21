from pathlib import Path
import json
import pandas as pd
import duckdb


def build():
    d = pd.read_csv("data/raw/motor.csv", sep=";")
    assert d.shape == (354140, 47) and not d.duplicated(["year", "insured_id"]).any()
    assert (
        d.total_exposure.between(0, 1).all()
        and d[["total_claims", "total_incurred", "total_premium"]].ge(0).all().all()
    )
    con = duckdb.connect()
    con.register("motor", d)
    con.execute(Path("sql/cohort.sql").read_text())
    con.execute(Path("sql/diagnostics.sql").read_text())
    d[
        [
            "insured_id",
            "year",
            "policy_type",
            "policy_status",
            "total_exposure",
            "total_premium",
            "total_claims",
            "total_incurred",
        ]
    ].head(12).to_csv("artifacts/source_sample.csv", index=False)
    totals = ["total_premium", "total_incurred", "total_exposure", "total_claims"]
    for k in totals:
        assert (
            abs(con.sql(f"select sum({k}) from history").fetchall()[0][0] - d[k].sum())
            < 0.01
        )
    report = dict(
        rows=len(d),
        policies=d.insured_id.nunique(),
        missing=d.isna().sum().loc[lambda x: x > 0].to_dict(),
        duplicates=int(d.duplicated().sum()),
        zero_exposure=int(d.total_exposure.eq(0).sum()),
        premium_difference=float(
            (
                d.filter(regex="_premium$").drop(columns="total_premium").sum(axis=1)
                - d.total_premium
            )
            .abs()
            .sum()
        ),
        zero_loss_claim_rows=int(
            ((d.total_claims > 0) & (d.total_incurred == 0)).sum()
        ),
        max_loss=d.total_incurred.max(),
    )
    Path("artifacts/audit.json").write_text(json.dumps(report))
    d.groupby(["year", "policy_type", "policy_status"])[totals].sum().join(
        d.groupby(["year", "policy_type", "policy_status"]).size().rename("rows")
    ).to_csv("artifacts/portfolio.csv")
    h = pd.read_parquet("data/cohort.parquet")
    print(
        report,
        h.groupby("year").agg(
            {
                "id": "size",
                "persist": ["count", "mean"],
                "premium": "mean",
                "years_next": "min",
            }
        ),
    )
    print(h.eval("premium/exposure").describe(percentiles=[0.01, 0.5, 0.99]))
    return h


if __name__ == "__main__":
    build()
