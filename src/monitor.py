import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def psi(a, b):
    edges = np.unique(np.quantile(a.dropna(), np.arange(0.1, 1, 0.1)))

    def bins(x):
        y = np.histogram(x.dropna(), np.r_[-np.inf, edges, np.inf])[0] + 0.5
        return y / y.sum()

    p, q = bins(a), bins(b)
    return ((q - p) * np.log(q / p)).sum()


def alerts(ref, cur):
    rows = []

    def check(name, a, b, limit, action):
        rows.append(
            [name, a, b, limit, "Review" if abs(a - b) > limit else "Stable", action]
        )

    for k in ["annual", "claims", "prob", "cost", "ltv"]:
        check(
            k + " PSI", 0.0, psi(ref[k], cur[k]), 0.1, "Check mix and score stability"
        )
        check(
            k + " KS", 0.0, ks_2samp(ref[k], cur[k]).statistic, 0.1, "Compare vintages"
        )
    check(
        "Vehicle missing",
        ref.vehicle.isna().mean(),
        cur.vehicle.isna().mean(),
        0.01,
        "Review feed quality",
    )
    check(
        "Unseen coverage", 0, (~cur.cover.isin(ref.cover)).mean(), 0, "Check mappings"
    )
    check(
        "Invalid exposure",
        0,
        (~cur.exposure.between(0.000001, 1)).sum(),
        0,
        "Quarantine affected scores",
    )
    check(
        "Negative share",
        (ref.ltv < 0).mean(),
        (cur.ltv < 0).mean(),
        0.05,
        "Review unit economics",
    )
    for c in sorted(ref.cover.unique()):
        check(
            c + " share",
            (ref.cover == c).mean(),
            (cur.cover == c).mean(),
            0.05,
            "Review portfolio shifts",
        )
    return pd.DataFrame(
        rows,
        columns=["Metric", "Reference", "Current", "Tolerance", "Status", "Action"],
    )
