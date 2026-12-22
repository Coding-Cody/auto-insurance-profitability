"""Synthetic landmark study. All future ledgers are separate from scoring inputs."""

import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from src.ltv_metrics import record
from xgboost import XGBRegressor


def generate(n=36000, seed=318):
    rng = np.random.default_rng(seed)
    step = np.arange(1, 61)
    channel = rng.choice(["Broker", "Direct", "Partner"], n, p=[0.4, 0.4, 0.2])
    broker = channel == "Broker"
    partner = channel == "Partner"
    cohort = rng.integers(1, 5, n)
    value = np.exp(rng.normal(0, 0.45, n))
    hidden = rng.normal(size=n)
    premium = (
        360 + 190 * value + broker * 48 + partner * 10 + rng.normal(0, 50, n)
    ).clip(240, 1800)
    freq = 0.28 * np.exp(0.47 * hidden + 0.22 * (value - 1).clip(-1, 2) + partner * 0.2)
    claims = rng.poisson(freq[:, None] / 12, (n, 60))
    loss = rng.gamma(0.85 * claims, 1040) * np.power(1.035, (step - 1) // 12)
    contacts = rng.poisson(0.17 + 0.08 * (hidden[:, None] > 0) + 0.8 * claims)
    price = premium[:, None] * np.power(1.02, (step - 1) // 12) / 12
    # A cancellation occurs at month-end after the current month's contribution.
    hazard = np.clip(
        (0.007 + 0.002 * partner - 0.001 * broker + 0.002 * (hidden > 0))[:, None]
        + 0.105 * (step % 12 == 0)
        + 0.052 * (claims > 0)
        + 0.01 * (contacts > 1),
        0.001,
        0.75,
    )
    alive = np.cumprod(rng.random((n, 60)) >= hazard, axis=1).astype(bool)
    risk = np.column_stack([np.ones(n, bool), alive[:, :-1]])
    discount = np.power(1.05, -step / 12)
    cash = (price * 0.77 - loss) * risk * discount
    # Administrative observation window assigned independently of cancellation given channel.
    dropout = np.where(partner, 0.70, np.where(broker, 0.30, 0.50))
    cutoff = np.where(rng.random(n) < dropout, rng.integers(7, 60, n), 60)
    return dict(
        channel=channel,
        cohort=cohort,
        value=value,
        premium=premium,
        claims=claims,
        loss=loss,
        contacts=contacts,
        alive=alive,
        risk=risk,
        cash=cash,
        pv_premium=price * risk * discount,
        cutoff=cutoff,
    )


def early_features(d, k):
    if k not in (1, 3, 6):
        raise ValueError("Unsupported landmark")
    return np.column_stack(
        [
            d["premium"],
            d["value"],
            d["channel"] == "Broker",
            d["channel"] == "Partner",
            d["claims"][:, :k].sum(1),
            np.log1p(d["loss"][:, :k].sum(1)),
            d["contacts"][:, :k].sum(1),
            d["contacts"][:, k - 1],
        ]
    )


def ipcw(cash, observed, channels):
    """Estimate G from assigned observation windows, including policies that exit early."""
    pseudo = np.zeros(len(cash))
    audit = []
    for group in np.unique(channels):
        idx = channels == group
        g = observed[idx].mean(0)
        if g.min() <= 0:
            raise ValueError("No follow-up support for this horizon")
        pseudo[idx] = (np.where(observed[idx], cash[idx], 0) / g).sum(1)
        w = observed[idx, -1] / g[-1]
        audit.append(
            dict(
                Channel=group,
                Policies=idx.sum(),
                Support=g[-1],
                MaxWeight=1 / g.min(),
                Effective=w.sum() ** 2 / np.dot(w, w),
            )
        )
    return pseudo, audit


def risk_curves(x, alive, risk, observed, train, g, months):
    # Collapse risk months per policy into renewal-month and ordinary-month bins.
    # Identical covariates inside each bin give an exact weighted likelihood.
    samples = []
    weights = []
    targets = []
    for renewal in [False, True]:
        included = risk & observed & ((months % 12 == 0) == renewal) & train[:, None]
        for event in [0, 1]:
            count = (included & ((~alive) == event)).sum(1)
            use = count > 0
            samples.append(np.c_[x[use], np.full(use.sum(), float(renewal))])
            weights.append(count[use])
            targets.append(np.full(use.sum(), event))
    model = LogisticRegression(max_iter=300).fit(
        np.vstack(samples),
        np.concatenate(targets),
        sample_weight=np.concatenate(weights),
    )
    probs = [model.predict_proba(np.c_[x, np.full(len(x), j)])[:, 0] for j in [0, 1]]
    forecast = np.cumprod(
        np.where(months % 12 == 0, probs[1][:, None], probs[0][:, None]), axis=1
    )
    km = np.empty_like(forecast)
    for group in np.unique(g):
        mask = (g == group) & train
        riskset = risk[mask] & observed[mask]
        events = (riskset & ~alive[mask]).sum(0)
        if not riskset.sum(0).all():
            raise ValueError("Empty risk set")
        km[g == group] = np.cumprod(1 - events / riskset.sum(0))
    return km, forecast, model


def simulate(store):
    d = generate()
    diagnostics = []
    support = []
    examples = []
    totals = []
    for k in (1, 3, 6):
        keep = d["alive"][:, k - 1]
        ids = np.flatnonzero(keep)
        train = ids < 22000
        valid = (ids >= 22000) & (ids < 28000)
        test = ids >= 28000
        g = d["channel"][keep]
        c = d["cohort"][keep]
        months = np.arange(k + 1, 61)
        cash = d["cash"][keep, k:]
        earned = d["pv_premium"][keep, k:].sum(1)
        y = cash.sum(1)
        status = d["alive"][keep, k:]
        risk = d["risk"][keep, k:]
        known = d["cash"][keep, :k].sum(1)
        observed = d["cutoff"][keep, None] >= months
        naive = np.where(observed[train], cash[train], 0).sum(1)
        completed = (observed[train] | ~risk[train]).all(1)
        ipw, diag = ipcw(cash[train], observed[train], g[train])
        support.extend(dict(Window=k, **row) for row in diag)
        raw = early_features(d, k)[keep]
        scaler = StandardScaler().fit(raw[train])
        x = scaler.transform(raw)
        km, forecast, hazard = risk_curves(x, status, risk, observed, train, g, months)
        means = {ch: ipw[g[train] == ch].mean() for ch in np.unique(g)}
        avg = np.array([means[ch] for ch in g])
        pred = {"Channel benchmark": (avg, km)}
        fitted = {"scaler": scaler, "hazard": hazard}
        for method, outcome, mask in [
            ("Ridge IPCW", ipw, np.ones(len(ipw), bool)),
            ("XGBoost truncated", naive, np.ones(len(ipw), bool)),
            ("XGBoost complete", naive, completed),
            ("XGBoost IPCW", ipw, np.ones(len(ipw), bool)),
        ]:
            reg = (
                Ridge(alpha=100)
                if method.startswith("Ridge")
                else XGBRegressor(
                    n_estimators=110,
                    max_depth=3,
                    learning_rate=0.05,
                    min_child_weight=80,
                    reg_lambda=20,
                    n_jobs=2,
                    random_state=42,
                    tree_method="hist",
                )
            )
            reg.fit(x[train][mask], outcome[mask])
            pred[method] = (reg.predict(x).astype(float), forecast)
            fitted[method] = reg
        joblib.dump(fitted, f"artifacts/month_{k}.joblib")
        diagnostics.append(
            dict(
                Window=k,
                Eligible=train.sum(),
                Censored=(~completed).sum(),
                Truth=y[train].mean(),
                Truncated=naive.mean(),
                Complete=naive[completed].mean(),
                IPCW=ipw.mean(),
            )
        )
        for split, ix in [("Validation", valid), ("Test", test)]:
            selection = {name: (p[ix], s[ix]) for name, (p, s) in pred.items()}
            record(
                "Monthly",
                k,
                split,
                selection,
                y[ix],
                status[ix],
                earned[ix],
                g[ix],
                c[ix],
                *store,
            )
        for name, (p, surv) in pred.items():
            # The diagnostic comparison uses the same survivors across windows, after fitting.
            matched = test & d["alive"][ids, 5]
            truth = known + y
            estimate = known + p
            totals.append(
                dict(
                    Model=name,
                    Window=k,
                    Policies=test.sum(),
                    Known=known[test].mean(),
                    Remaining=p[test].mean(),
                    Forecast=estimate[test].mean(),
                    Observed=truth[test].mean(),
                    MAE=abs(estimate[test] - truth[test]).mean(),
                    Matched=int(matched.sum()),
                    MatchedMAE=abs(estimate[matched] - truth[matched]).mean(),
                )
            )
            for i in np.flatnonzero(matched)[:40]:
                examples.append(
                    dict(
                        Window=k,
                        Model=name,
                        ID=int(ids[i]),
                        Channel=g[i],
                        Claims=int(raw[i, 4]),
                        Contacts=int(raw[i, 6]),
                        Known=known[i],
                        Remaining=p[i],
                        Forecast=estimate[i],
                        Observed=truth[i],
                        Survival=surv[i, -1],
                    )
                )
        print("Simulated", k, diagnostics[-1], flush=True)
    for name, rows in [
        ("censoring", diagnostics),
        ("support", support),
        ("examples", examples),
        ("lifetime", totals),
    ]:
        pd.DataFrame(rows).to_csv("artifacts/ltv_" + name + ".csv", index=False)
