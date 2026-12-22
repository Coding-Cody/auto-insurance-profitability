"""Reproducible direct discounted-value challengers on annual policy data."""

import joblib
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier, XGBRegressor
from src.model import transformer, features, score
from src.ltv_metrics import record


def tree(depth=2, binary=False):
    cls = XGBClassifier if binary else XGBRegressor
    return cls(
        n_jobs=2,
        n_estimators=90,
        learning_rate=0.05,
        max_depth=depth,
        min_child_weight=60,
        reg_lambda=15,
        random_state=42,
        tree_method="hist",
        objective="binary:logistic" if binary else "reg:squarederror",
    )


def annual_outcomes(h, years):
    """Year one matches the legacy continuation proxy. Two years include partial cash flows."""
    d = h[h.year == 2022].dropna(subset=["persist"]).copy()
    if years == 1:
        d = pd.concat([d, h[h.year == 2023].dropna(subset=["persist"])])
    first = d.persist.to_numpy()
    cash = (d.premium_next * 0.77 - d.loss_next).to_numpy() / 1.05
    prem = d.premium_next.to_numpy() / 1.05
    if years == 1:
        return d, first * cash, first[:, None], prem
    second = h.query("year==2023").set_index("id").reindex(d.id)
    if second.persist.isna()[first == 1].any():
        raise ValueError("Unresolved annual censoring")
    later = (
        second[["premium_next", "loss_next", "persist"]].fillna(0).to_numpy()
        * first[:, None]
    )
    return (
        d,
        cash + (0.77 * later[:, 0] - later[:, 1]) / 1.05**2,
        np.c_[first, later[:, 2]],
        prem + later[:, 0] / 1.05**2,
    )


def conditional_status(x, train, status, binary):
    curves = []
    fitted = []
    for j in range(status.shape[1]):
        risk = train if j == 0 else train & (status[:, j - 1] == 1)
        model = tree(binary=True) if binary else LogisticRegression(C=0.1, max_iter=400)
        model.fit(x[risk], status[risk, j])
        curves.append(model.predict_proba(x)[:, 1])
        fitted.append(model)
    return np.cumprod(np.column_stack(curves), axis=1), fitted


def follow_up(h, raw):
    """Landmark life table. A first missing status ends observable follow-up."""
    lookup = h.set_index(["id", "year"]).persist
    joined = h.merge(
        raw,
        left_on=["id", "year"],
        right_on=["insured_id", "year"],
        validate="one_to_one",
    )
    records = []
    for window in (0, 1, 3, 6):
        pool = joined
        if window:
            pool = pool[
                (pool.business_type == "NB")
                & (pool.tenure == 1)
                & (pool.exposure <= window / 12)
            ]
        at_risk = pool[["id", "year"]].copy()
        survival = 1.0
        for j in [1, 2, 3]:
            upcoming = lookup.reindex(
                pd.MultiIndex.from_arrays([at_risk.id, at_risk.year + j - 1])
            ).to_numpy()
            observed = int(np.isfinite(upcoming).sum())
            events = int((upcoming == 0).sum())
            if observed:
                survival *= 1 - events / observed
            records.append(
                dict(
                    Window=window,
                    Year=j,
                    Starting=len(at_risk),
                    Censored=len(at_risk) - observed,
                    Observed=observed,
                    Cancelled=events,
                    Survival=survival if observed else np.nan,
                )
            )
            at_risk = at_risk[upcoming == 1].copy()
    return pd.DataFrame(records)


def real(h, b, years, store, raw):
    d, y, status, premium = annual_outcomes(h, years)
    study = "Annual" if years == 1 else "Two years"
    train = ((d.year == 2022) & (d.id % 5 != 0)).to_numpy()
    val = ((d.year == 2022) & (d.id % 5 == 0)).to_numpy()
    test = (d.year == 2023).to_numpy()
    if years == 2:
        # Policy split within the sole mature vintage.
        buckets = np.random.default_rng(42).permutation(len(d)) % 5
        train, val, test = buckets >= 2, buckets == 1, buckets == 0
    f = pd.concat([features(v) for _, v in d.groupby("year", sort=False)])
    assert f.index.equals(d.index)
    prep = transformer().fit(f[train])
    x = prep.transform(f)
    g = d.cover.to_numpy()
    cohort = np.ceil(d.exposure * 12).astype(int).to_numpy()
    nb = (
        raw.set_index(["insured_id", "year"])
        .business_type.reindex(pd.MultiIndex.from_arrays([d.id, d.year]))
        .eq("NB")
        .to_numpy()
    )
    annual = (d.premium / d.exposure).to_numpy()
    pred = {}
    bundle = {"prep": prep}
    base_y = np.zeros(len(d))
    base_s = np.zeros_like(status)
    for group in np.unique(g):
        mask = g == group
        tr = mask & train
        base_s[mask] = status[tr].mean(axis=0)
        base_y[mask] = y[tr].mean()
        if years == 1:
            rate = d.loc[tr, "loss_next"].sum() / d.loc[tr, "years_next"].sum()
            base_y[mask] = base_s[mask, 0] * (annual[mask] * 0.77 - rate) / 1.05
    pred["Coverage benchmark"] = (base_y, base_s)
    if years == 1:
        s = pd.concat([score(v, b) for _, v in d.groupby("year", sort=False)])
        pred["Component GLMs"] = (
            (s.prob * (s.annual * 0.77 - s.cost) / 1.05).to_numpy(),
            s.prob.to_numpy()[:, None],
        )
    logistic, bundle["logistic"] = conditional_status(x, train, status, False)
    boosted, bundle["boosted"] = conditional_status(x, train, status, True)
    for name, reg in [
        ("Ridge", Ridge(alpha=100)),
        ("XGBoost depth 2", tree(2)),
        ("XGBoost depth 4", tree(4)),
    ]:
        reg.fit(x[train], y[train])
        bundle[name] = reg
        pred[name] = (
            reg.predict(x).astype(float),
            logistic if name == "Ridge" else boosted,
        )
    if years == 2:
        # Decompose the two calendar-year cash flows at the start of each risk period.
        first = (d.premium_next * 0.77 - d.loss_next).to_numpy() / 1.05
        estimate = np.zeros(len(d))
        for j, target in enumerate([first, y - first]):
            risk = train if j == 0 else train & (status[:, 0] == 1)
            model = Ridge(alpha=100).fit(x[risk], target[risk])
            estimate += model.predict(x) * (1 if j == 0 else logistic[:, 0])
            bundle[f"margin{j}"] = model
        pred["Annual contribution × survival"] = (estimate, logistic)
    joblib.dump(bundle, f"artifacts/direct_{years}.joblib")
    for window in [0, 1, 3, 6]:
        select = (
            np.ones(len(d), bool)
            if not window
            else nb
            & (d.exposure.to_numpy() <= window / 12)
            & (d.tenure.to_numpy() == 1)
        )
        for split, mask in [("Validation", val), ("Test", test)]:
            ix = mask & select
            choices = {k: (p[ix], s[ix]) for k, (p, s) in pred.items()}
            record(
                study,
                window,
                split,
                choices,
                y[ix],
                status[ix],
                premium[ix],
                g[ix],
                cohort[ix],
                *store,
            )
    print(study, train.sum(), val.sum(), test.sum(), flush=True)


@threadpool_limits.wrap(limits=2)
def run(h, b):
    from src.monthly import simulate

    raw = pd.read_csv(
        "data/raw/motor.csv", sep=";", usecols=["insured_id", "year", "business_type"]
    )
    follow_up(h, raw).to_csv("artifacts/ltv_followup.csv", index=False)
    store = ([], [], [])
    for years in [1, 2]:
        real(h, b, years, store, raw)
    simulate(store)
    for name, parts in zip(["metrics", "groups", "curves"], store):
        pd.concat(parts, ignore_index=True).to_csv(
            "artifacts/ltv_" + name + ".csv", index=False
        )


if __name__ == "__main__":
    run(pd.read_parquet("data/cohort.parquet"), joblib.load("artifacts/v1.joblib"))
