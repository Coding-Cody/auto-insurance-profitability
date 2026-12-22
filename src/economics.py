from dataclasses import dataclass, replace
import pandas as pd
import numpy as np


@dataclass(frozen=True)
class Terms:
    horizon: int = 5
    discount: float = 0.05
    growth: float = 0.02
    trend: float = 0.0265
    expense: float = 0.15
    commission: float = 0.08
    future_shift: float = 0
    budget: int = 8000
    capacity: int = 800
    fee: float = 8
    uplift: float = 0.03


def value(d, t):
    x = d.copy()
    x["churn"] = 1 - x.prob
    x["ratio"] = x.cost / x.annual
    x["contribution"] = x.annual * (1 - t.expense - t.commission) - x.cost
    x["conditional"] = 0.0
    survival = (x.prob + t.future_shift).clip(0, 1)
    rows = []
    for j in range(t.horizon):
        premium = x.annual * (1 + t.growth) ** j
        cost = x.cost * (1 + t.trend) ** j
        weight = survival**j
        pv = (
            weight
            * (premium * (1 - t.expense - t.commission) - cost)
            / (1 + t.discount) ** (j + 1)
        )
        x["conditional"] += pv
        rows.append(
            [
                j + 1,
                weight.mean(),
                premium.mean(),
                cost.mean(),
                (premium * (1 - t.expense - t.commission) - cost).mean(),
                pv.mean(),
                (x.prob * pv).sum(),
                (x.prob * x.conditional).sum(),
            ]
        )
    x["ltv"] = x.prob * x.conditional
    x["delta"] = (x.prob + t.uplift).clip(0, 1) - x.prob
    x["gain"] = x.delta * x.conditional - t.fee
    x["break_even"] = t.fee / x.conditional.where(x.conditional > 0)
    x["priority"] = x.churn * x.conditional
    return x, pd.DataFrame(
        rows,
        columns=[
            "Year",
            "Survival",
            "Premium",
            "Cost",
            "Contribution",
            "Conditional PV",
            "Expected PV",
            "Cumulative PV",
        ],
    )


def optimize(x, t):
    if t.fee <= 0 or min(t.budget, t.capacity) < 0:
        raise ValueError("Invalid constraints")
    k = min(int(t.budget // t.fee), t.capacity, len(x))
    rows = []
    for label, col in [
        ("Random", None),
        ("Churn", "churn"),
        ("Value", "conditional"),
        ("Churn × value", "priority"),
        ("Net profit", "gain"),
    ]:
        y = (
            x.sample(frac=1, random_state=42)
            if col is None
            else x.sort_values(col, ascending=False, kind="stable")
        )
        if col == "gain":
            y = y[(y.gain > 0) & (y.delta > 0) & (y.conditional > 0)]
        z = y.head(k)
        spent = len(z) * t.fee
        gain = z.gain.sum()
        add = z.delta.sum()
        rates = x.prob.add(z.delta, fill_value=0)
        rows.append(
            dict(
                Strategy=label,
                Contacts=len(z),
                Spend=spent,
                Renewals=add,
                Contribution=gain + spent,
                Profit=gain,
                ROI=gain / spent if spent else np.nan,
                CPA=spent / add if add > 0 else np.nan,
                LossRatio=(rates * x.cost).sum() / (rates * x.annual).sum(),
                Unused=t.budget - spent,
                NextROI=(
                    y.iloc[k].gain / t.fee if len(y) > k and k < t.capacity else np.nan
                ),
            )
        )
    return pd.DataFrame(rows), z


def scenarios(d, t):
    # Illustrative shares of total loss. Each shock replaces the selected trend.
    cases = {
        "Baseline": (0.02, 0.0265),
        "Repair pressure": (0.02, 0.7 * 0.0265 + 0.3 * 0.11),
        "Theft pressure": (0.02, 0.85 * 0.0265 + 0.15 * 0.102),
        "Premium lag": (0, 0.045),
        "Adverse": (0.01, 0.069),
        "Claims improvement": (0.02, -0.016),
        "Selected": (t.growth, t.trend),
    }
    paths = []
    for name, (g, r) in cases.items():
        x, p = value(d, replace(t, growth=g, trend=r))
        if name == "Baseline":
            base = x.ltv
        paths.append(
            p.assign(
                Scenario=name,
                Trend=r,
                Growth=g,
                Negative=(x.ltv < 0).sum(),
                NewlyNegative=((base >= 0) & (x.ltv < 0)).sum(),
            )
        )
    return pd.concat(paths, ignore_index=True)
