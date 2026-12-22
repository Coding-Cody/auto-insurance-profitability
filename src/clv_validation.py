"""Out-of-time backtest of the first cash flow in the policy value model."""

from dataclasses import replace
import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from src.economics import Terms, value

METRICS = [
    "Coverage × cohort WAPE",
    "Coverage bias magnitude",
    "Value concordance",
    "Persistence calibration gap",
    "One-year Brier score",
    "Individual MAE",
]
PROFILES = {
    "Portfolio planning": [25, 25, 20, 15, 10, 5],
    "Segment budgeting": [40, 30, 10, 10, 5, 5],
    "Individual prioritization": [5, 5, 40, 15, 10, 25],
}
BASELINES = ["Portfolio mean", "Coverage means"]


def training_means(train):
    """Learn simple benchmarks only on the development fold."""
    if not train.year.eq(2022).all() or (train.id % 5 == 0).any():
        raise ValueError("Only the 2022 training fold may define the benchmark")

    def summarize(g):
        exposed = g[g.years_next > 0]
        return dict(
            rate=g.persist.mean(),
            cost=exposed.loss_next.sum() / exposed.years_next.sum(),
        )

    rows = [dict(group="All", **summarize(train))]
    rows.extend(dict(group=k, **summarize(g)) for k, g in train.groupby("cover"))
    return pd.DataFrame(rows)


def concordance(y, p):
    """Comparable pairs exclude equal outcomes. A tied prediction earns half credit."""

    def pairs(x):
        n = pd.Series(x).value_counts().to_numpy(dtype=np.int64)
        return (len(x) * (len(x) - 1) - np.dot(n, n - 1)) // 2

    ny, npred = pairs(y), pairs(p)
    if not ny:
        return np.nan
    if not npred:
        return 0.5
    # Convert tau-b's geometric denominator to the number of outcome-untied pairs.
    return 0.5 * (1 + kendalltau(y, p).statistic * np.sqrt(npred / ny))


def evaluate(h, means, baseline):
    t = replace(Terms(), horizon=1)
    load = 1 - t.expense - t.commission
    lookup = means.set_index("group")
    group = h.cover if baseline == BASELINES[1] else pd.Series("All", index=h.index)
    reference = h.assign(prob=group.map(lookup.rate), cost=group.map(lookup.cost))
    if reference[["prob", "cost"]].isna().any().any():
        raise ValueError("Missing training reference")
    d = h[["cover", "actual", "prob", "earned"]].copy()
    d["cohort"] = (h.year - h.tenure + 1).astype(int)
    d["target"] = h.actual * (h.earned * load - h.actual_loss) / (1 + t.discount)
    d["premium"] = h.earned / (1 + t.discount)
    d["model"] = value(h, t)[0].ltv
    d["reference"] = value(reference, t)[0].ltv
    d["ref_prob"] = reference.prob
    # Both forecasts are audited on identical policy groups.
    d["band"] = pd.qcut(d.prob.rank(method="first"), 10, labels=False) + 1
    cal = (
        d.groupby("band")
        .agg(
            Policies=("actual", "size"),
            Observed=("actual", "mean"),
            Model=("prob", "mean"),
            Reference=("ref_prob", "mean"),
        )
        .reset_index()
    )

    def totals(keys):
        a = d.groupby(keys)[["target", "model", "reference", "premium"]].sum()
        a["Policies"] = d.groupby(keys).size()
        a["Gap"] = a.model - a.target
        a["Bias"] = a.Gap / a.premium
        return a.reset_index()

    cells = totals(["cover", "cohort"])
    covers = totals(["cover"])
    scores = {}
    details = []
    for name, col, p in [
        ("Model", "model", "prob"),
        ("Reference", "reference", "ref_prob"),
    ]:
        error = d[col] - d.target
        scores[name] = [
            (cells[col] - cells.target).abs().sum() / cells.target.abs().sum(),
            np.sqrt(
                np.average(
                    ((covers[col] - covers.target) / covers.premium) ** 2,
                    weights=covers.premium,
                )
            ),
            concordance(d.target, d[col]),
            np.average((cal[name] - cal.Observed).abs(), weights=cal.Policies),
            ((d[p] - d.actual) ** 2).mean(),
            error.abs().mean(),
        ]
        details.append(
            dict(
                Forecast=name,
                Total=d[col].sum(),
                Gap=error.sum(),
                Bias=error.sum() / d.premium.sum(),
                RMSE=np.sqrt((error**2).mean()),
                Median=error.abs().median(),
                P90=error.abs().quantile(0.90),
            )
        )
    metrics = pd.DataFrame(scores, index=METRICS)
    losses = metrics.copy()
    losses.loc["Value concordance"] = 1 - losses.loc["Value concordance"]
    metrics["Score"] = relative_score(losses.Model, losses.Reference)
    return metrics, cells, covers, cal, pd.DataFrame(details), d.target.sum()


def relative_score(loss, reference):
    """Bounded paired comparison, with a neutral result for two perfect forecasts."""
    if (
        not np.isfinite([loss, reference]).all()
        or (np.asarray([loss, reference]) < 0).any()
    ):
        raise ValueError("Each metric requires two finite, non-negative losses")
    total = loss + reference
    return np.divide(
        100 * reference, total, out=np.full(np.shape(total), 50.0), where=total != 0
    )


def composites(metrics):
    weights = pd.DataFrame(PROFILES, index=METRICS)
    if not weights.sum().eq(100).all():
        raise ValueError("Weights must sum to 100")
    return weights.T.dot(metrics.Score) / 100
