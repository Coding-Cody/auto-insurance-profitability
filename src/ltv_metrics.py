"""Comparable target-specific scores. No test result participates in selection."""

import numpy as np
import pandas as pd
from src.clv_validation import concordance, PROFILES, relative_score

KEYS = ["WAPE", "Bias", "Concordance", "Calibration", "Brier", "MAE"]


def grouped(y, p, g, c):
    d = pd.DataFrame(dict(Group=g, Cohort=c, Actual=y, Predicted=p))
    q = (
        d.groupby(["Group", "Cohort"])
        .agg(
            Policies=("Actual", "size"),
            Observed=("Actual", "sum"),
            Forecast=("Predicted", "sum"),
        )
        .reset_index()
    )
    q["Gap"] = q.Forecast - q.Observed
    return q


def measure(y, p, status, surv, premium, g, c):
    """All arrays restricted to an independently observed evaluation cohort."""
    q = grouped(y, p, g, c)
    actual = q.Observed.abs().sum()
    if actual <= 0:
        raise ValueError("No absolute contribution to normalize")
    by = pd.DataFrame(dict(g=g, gap=p - y, premium=premium)).groupby("g").sum()
    bias = np.sqrt(np.average((by.gap / by.premium) ** 2, weights=by.premium))
    if (
        surv.shape != status.shape
        or (np.diff(surv, axis=1) > 1e-8).any()
        or not ((surv >= 0) & (surv <= 1)).all()
    ):
        raise ValueError("Invalid survival curve")
    # Same segments for all forecasts. Report time-averaged absolute gaps.
    error = surv - status
    cal = pd.DataFrame(error).groupby([g, c]).sum().abs().sum().mean() / len(y)
    return dict(
        WAPE=q.Gap.abs().sum() / actual,
        Bias=bias,
        Concordance=concordance(y, p),
        SurvivalRank=concordance(status.sum(1), surv.sum(1)),
        Calibration=cal,
        Brier=np.mean(error**2),
        MAE=np.mean(abs(p - y)),
        RMSE=np.mean((p - y) ** 2) ** 0.5,
        Observed=y.mean(),
        Forecast=p.mean(),
        Gap=(p - y).mean(),
        Policies=len(y),
    )


def compare(candidates, y, status, premium, g, c):
    records = []
    for model, (p, surv) in candidates.items():
        records.append({"Model": model, **measure(y, p, status, surv, premium, g, c)})
    frame = pd.DataFrame(records)
    loss = frame[KEYS].to_numpy(copy=True)
    loss[:, 2] = 1 - loss[:, 2]
    ref = np.broadcast_to(loss[0], loss.shape)
    scores = relative_score(loss, ref)
    for k, w in PROFILES.items():
        frame[k] = scores @ np.asarray(w) / 100
    return frame


def paired_interval(y, p, ref, seed=71):
    """Paired policy bootstrap for MAE difference, conditional on fitted models."""
    delta = np.abs(y - p) - np.abs(y - ref)
    rng = np.random.default_rng(seed)
    means = [rng.choice(delta, len(delta)).mean() for _ in range(400)]
    return np.quantile(means, [0.025, 0.975])


def record(
    study, window, split, candidates, y, status, premium, g, c, rows, groups, curves
):
    report = compare(candidates, y, status, premium, g, c)
    info = dict(Study=study, Window=window, Split=split)
    rows.append(report.assign(**info))
    ref = next(iter(candidates.values()))[0]
    if split == "Test":
        for name, (p, s) in candidates.items():
            q = grouped(y, p, g, c)
            groups.append(q.assign(Model=name, **info))
            low, high = paired_interval(y, p, ref)
            curves.append(
                pd.DataFrame(
                    {
                        "Period": np.arange(1, s.shape[1] + 1),
                        "Observed": status.mean(axis=0),
                        "Forecast": s.mean(axis=0),
                        "Brier": ((status - s) ** 2).mean(axis=0),
                        "Low": low,
                        "High": high,
                        "Model": name,
                        **info,
                    }
                )
            )
