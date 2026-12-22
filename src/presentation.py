"""Human-readable labels and responsive tables for both interview views."""

from html import escape
from numbers import Real
import pandas as pd
import streamlit as st

COVERAGE = {
    "TP": "Third-party liability",
    "TPG": "Third-party liability with glass",
    "CC": "Extended third-party coverage",
    "COMP_E": "Comprehensive with deductible",
    "COMP_N": "Comprehensive without deductible",
}
LABELS = {
    "id": "Policy ID",
    "insured_id": "Policy ID",
    "age": "Vehicle age",
    "vehicle": "Vehicle value",
    "log_vehicle": "Vehicle value",
    "log_premium": "Annual premium",
    "log_loss": "Prior losses",
    "missingindicator_log_vehicle": "Missing vehicle value",
    "exposure": "Years exposed",
    "annual": "Annual premium",
    "premium": "Premium",
    "claims": "Claims",
    "losses": "Incurred losses",
    "bonus": "Bonus rating",
    "payment": "Payment schedule",
    "fuel": "Fuel type",
    "tenure": "Years observed",
    "cover": "Coverage",
    "policy_type": "Coverage",
    "policy_status": "Status",
    "rows": "Policies",
    "total_premium": "Total premium",
    "total_incurred": "Incurred losses",
    "total_exposure": "Exposed years",
    "total_claims": "Claims",
    "earlier_claims": "Prior claims",
    "prob": "Persistence",
    "cost": "Loss cost",
    "ltv": "Policy value",
    "gain": "Net gain",
    "original": "Source rows",
    "matched": "Followed up",
    "continued": "Still active",
    "EUR_total": "Total premium",
    "EUR_eligible": "Eligible premium",
    "losses_total": "Total losses",
    "losses_eligible": "Eligible losses",
    "mean_recent_claims": "Recent claims",
    "n": "Rows",
    "ms": "Score time (ms)",
    "model": "Model",
    "ratio": "Forecast / actual",
    "pred": "Predicted",
    "obs": "Observed",
    "weight": "Policies",
    "churn_AP": "Churn AP",
    "precision10": "Precision at 10%",
    "recall10": "Recall at 10%",
    "logloss": "Log loss",
    "LossRatio": "Loss ratio",
    "NextROI": "Next call ROI",
    "CPA": "Cost per renewal",
    "Growth": "Premium growth",
    "Trend": "Loss trend",
    "NewlyNegative": "Newly negative",
    "Negative": "Negative policies",
    "predicted_count": "Expected claims",
    "active": "Active share",
    "forecast": "Forecast losses",
    "observed": "Actual losses",
    "Combined proxy": "Combined ratio",
    "Lower": "Lower 95%",
    "Upper": "Upper 95%",
    "ATE": "Renewal lift",
    "Net per assigned": "Net per policy",
    "Low %": "Low",
    "High %": "High",
    "Recent trend %": "Recent trend",
    "Loss ratio %": "Loss ratio",
    "Annual": "Annual premium",
    "conditional": "Conditional value",
    "frequency": "Claim frequency",
    "severity": "Claim severity",
    "renewal": "Persistence",
    "Cumulative PV": "Cumulative value",
    "Conditional PV": "Value if renewed",
    "Expected PV": "Expected value",
    "predicted": "Predicted",
    "Revenue CAD thousands": "Revenue (CA$000)",
    "Pre-tax CAD thousands": "Pre-tax (CA$000)",
}
EURO = set(
    "annual premium vehicle losses margin ltv total_premium total_incurred Annual Losses Severity Contribution Profit Spend Unused CPA Gain Average forecast observed contribution EUR_total EUR_eligible losses_total losses_eligible Premium Cost Margin".split()
) | {"Loss cost", "Premium per year", "Conditional PV", "Expected PV", "Cumulative PV"}
PERCENT = set(
    "Persistence Survival ROI NextROI LossRatio prob active pred obs ratio precision10 recall10".split()
) | {"Loss ratio", "Active share", "Combined proxy", "Captured cancellations"}


def label(key):
    return LABELS.get(
        key, key.replace("_", " ")[:1].upper() + key.replace("_", " ")[1:]
    )


def format_cell(key, v, style=None):
    if pd.isna(v):
        return "—"
    if not isinstance(v, Real):
        return str(v)
    if style is None:
        if key in EURO:
            style = "€{:,.0f}"
        elif key in PERCENT:
            style = "{:,.1%}"
        elif key.endswith(" %"):
            style = "{:,.1f}%"
        elif key in ("ATE", "Lower", "Upper"):
            return f"{v*100:+.2f} pp"
        elif key == "Net per assigned":
            style = "€{:,.2f}"
        elif key in (
            "AUC",
            "Brier",
            "logloss",
            "churn_AP",
            "coefficient",
            "Frequency",
            "deviance",
        ):
            style = "{:,.3f}"
        elif key in ("year", "Year", "id", "insured_id"):
            style = "{:.0f}"
        elif key in ("Growth", "Trend"):
            style = "{:.2%}"
        elif key in ("Renewals", "total_exposure", "predicted_count"):
            style = "{:,.1f}"
        elif key == "exposure":
            style = "{:.3f}"
        else:
            style = "{:,.0f}" if float(v).is_integer() else "{:,.2f}"
    return style.format(v).replace("€-", "−€").replace("CA$-", "−CA$")


CSS = """<style>
.ins-report {container-type:inline-size; width:100%; color:var(--ink); font-variant-numeric:tabular-nums}
.ins-report .scrollbox {max-height:26rem;overflow:auto;border:1px solid var(--line);border-radius:8px;background:var(--panel)}
.ins-report table {width:100%;font-size:.88rem; border-spacing:0; border-collapse:separate;line-height:1.35}
.ins-report th,.ins-report td {padding:.64rem .78rem;text-align:left;border:0;border-bottom:1px solid var(--line);overflow-wrap:anywhere}
.ins-report th {position:sticky;top:0;background:var(--soft-mid);color:var(--ink);font-size:.81rem;font-weight:700}
.ins-report tr:last-child td {border-bottom:0}
.ins-report tr:hover td {background:var(--soft)}
.ins-report .num {text-align:right}
.ins-report td.num {white-space:nowrap}
@container (max-width: 720px) {
 .ins-report thead {display:none}
 .ins-report table,.ins-report tbody,.ins-report tr {display:block}
 .ins-report tr+tr {border-top:1px solid var(--line)}
 .ins-report td,.ins-report td.num {display:flex;justify-content:space-between;gap:1rem;white-space:normal;text-align:right;border:0;padding:.28rem .8rem}
 .ins-report td:before {content:attr(data-name);color:var(--muted);text-align:left}
 .ins-report td:first-child {background:var(--soft-mid);font-weight:700;padding:.55rem .8rem}
 .ins-report td:last-child {padding-bottom:.65rem}
}
</style>"""


def table(d, formats=None):
    formats = formats or {}
    keys = list(d.columns)
    names = [escape(label(k)) for k in keys]
    classes = ["num" if pd.api.types.is_numeric_dtype(d[k]) else "txt" for k in keys]
    header = "".join(
        f'<th scope="col" class="{c}">{name}</th>' for name, c in zip(names, classes)
    )
    rows = []
    for row in d.itertuples(index=False, name=None):
        cells = "".join(
            f'<td class="{c}" data-name="{name}">{escape(format_cell(k,v,formats.get(k)))}</td>'
            for k, v, name, c in zip(keys, row, names, classes)
        )
        rows.append("<tr>" + cells + "</tr>")
    st.html(
        CSS
        + f'<div class="ins-report"><div class="scrollbox"><table><thead><tr>{header}</tr></thead><tbody>{"".join(rows)}</tbody></table></div></div>'
    )


def projection_table(d):
    st.subheader("Discounted cash flows")
    a, b = st.tabs(["Value over time", "Annual economics"])
    with a:
        table(d[["Year", "Survival", "Conditional PV", "Expected PV", "Cumulative PV"]])
    with b:
        table(d[["Year", "Premium", "Cost", "Margin"]])
