import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from scipy.stats import norm


def sample_size(p, mde, power):
    q = p + mde / 2
    return int(
        np.ceil(2 * q * (1 - q) * ((norm.ppf(0.975) + norm.ppf(power)) / mde) ** 2)
    )


def trial(x):
    rng = np.random.default_rng(42)
    d = x.sample(40000, replace=True, random_state=71)
    p = d.prob.to_numpy()
    v = d.conditional.to_numpy()
    a = rng.binomial(1, 0.5, len(d))
    effect = 0.015 + 0.06 * (p < 0.78) - 0.03 * (p > 0.9) + rng.normal(0, 0.025, len(d))
    y = rng.binomial(1, np.clip(p + effect * a, 0, 1))
    cost = 8
    outcome = y * (v + rng.normal(0, 180, len(d))) - a * cost
    f = np.c_[p, v / 300, d.claims, d.exposure, d.cover.eq("TP"), p**2]
    train = np.arange(len(y)) < 24000
    test = ~train

    def fit(g, mask, target):
        return (
            LogisticRegression(max_iter=500)
            .fit(g[mask], y[mask])
            .predict_proba(target)[:, 1]
        )

    s = np.c_[f, a]
    single = fit(s, train, np.c_[f[test], np.ones(test.sum())]) - fit(
        s, train, np.c_[f[test], np.zeros(test.sum())]
    )
    twin = fit(f, train & (a == 1), f[test]) - fit(f, train & (a == 0), f[test])
    a, y, v, p, outcome = [z[test] for z in [a, y, v, p, outcome]]
    rows = []
    for label, mask in [
        ("All", p >= 0),
        ("Below 80%", p < 0.8),
        ("80% or above", p >= 0.8),
    ]:
        r, c = y[mask & (a == 1)], y[mask & (a == 0)]
        se = (r.var() / len(r) + c.var() / len(c)) ** 0.5
        diff = r.mean() - c.mean()
        rows.append(
            [
                label,
                len(r),
                len(c),
                diff,
                diff - 1.96 * se,
                diff + 1.96 * se,
                outcome[mask & (a == 1)].mean() - outcome[mask & (a == 0)].mean(),
            ]
        )
    pd.DataFrame(
        rows,
        columns=[
            "Segment",
            "Treated",
            "Controls",
            "ATE",
            "Lower",
            "Upper",
            "Net per assigned",
        ],
    ).to_csv("artifacts/trial.csv", index=False)
    curves = []
    for method, z in [
        ("S-learner", single),
        ("T-learner", twin),
        ("Churn", 1 - p),
        ("Random", rng.random(len(a))),
    ]:
        idx = np.argsort(-z)
        for k in range(0, len(a) + 1, 800):
            ids = idx[:k]
            gain = (2 * (2 * a[ids] - 1) * y[ids]).sum()
            curves.append(
                [
                    method,
                    k,
                    gain,
                    gain - k * (2 * (2 * a - 1) * y).mean(),
                    (2 * (2 * a[ids] - 1) * outcome[ids]).sum(),
                ]
            )
    pd.DataFrame(
        curves, columns=["Method", "Contacts", "Renewals", "Qini", "Net value"]
    ).to_csv("artifacts/curves.csv", index=False)
