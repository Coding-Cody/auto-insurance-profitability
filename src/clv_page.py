"""Interview view of the first observable CLV cash flow."""

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from src.clv_validation import BASELINES, PROFILES, METRICS, composites, evaluate
from src.presentation import table, format_cell
from utils.ui import render_insight
from utils.theme import THEME


@st.cache_data(max_entries=4, show_spinner=False)
def backtest(baseline, predictions, benchmarks):
    return evaluate(predictions, benchmarks, baseline)


def amount(x):
    return format_cell("Profit", x)


def diagnostics(metrics, cells, covers, cal, details, chart):
    st.subheader("1 · Where does the forecast miss?")
    fmts = ["{:.1%}", "{:.2%}", "{:.1%}", "{:.2%}", "{:.3f}", "€{:,.2f}"]
    report = metrics[["Model", "Reference"]].copy()
    for col in report:
        report[col] = [fmt.format(v) for fmt, v in zip(fmts, report[col])]
    report["Better direction"] = ["Lower", "Lower", "Higher", "Lower", "Lower", "Lower"]
    report["Score"] = metrics.Score
    table(report.rename_axis("Metric").reset_index(), {"Score": "{:.1f}"})
    st.caption(
        "WAPE measures absolute group errors relative to observed group value. Bias is measured against premium. Concordance is the share of correctly ordered policy pairs, with half credit for ties."
    )
    a, b, c, d = st.tabs(
        ["Portfolio errors", "Coverage bias", "Cohort errors", "Persistence"]
    )
    euros = {
        k: "€{:,.0f}"
        for k in [
            "Observed",
            "Forecast value",
            "Reference",
            "Gap",
            "Total",
            "RMSE",
            "Median",
            "P90",
        ]
    }
    with a:
        table(
            details.rename(
                columns={"Median": "Median error", "P90": "90th percentile"}
            ),
            {
                **euros,
                "Median error": "€{:,.0f}",
                "90th percentile": "€{:,.0f}",
                "Bias": "{:+.2%}",
            },
        )
        st.caption(
            "Gap is forecast minus the observed proxy. Bias divides this gap by discounted premium. RMSE gives large misses more weight. The median and 90th percentile describe absolute policy errors."
        )
    with b:
        st.write("**Forecast error as a share of premium**")
        f = px.bar(
            covers,
            x="Bias",
            y="cover",
            orientation="h",
            labels={"cover": "Coverage", "Bias": "Signed bias"},
            text_auto="+.1%",
        )
        f.update_traces(
            marker_color=[
                THEME["rose"] if v < 0 else THEME["accent"] for v in covers.Bias
            ]
        )
        chart(f.update_xaxes(tickformat=".0%"))
        table(
            covers[["cover", "Policies", "target", "model", "Gap", "Bias"]].rename(
                columns={"target": "Observed", "model": "Forecast value"}
            ),
            {**euros, "Bias": "{:+.2%}"},
        )
        st.caption(
            "Negative gaps mean the forecast was low. A small premium base can amplify a segment’s percentage error."
        )
    with c:
        sub = cells.sort_values("Gap", key=abs, ascending=False).copy()
        sub["Cohort"] = sub.cohort.astype(str)
        table(
            sub[["cover", "Cohort", "Policies", "target", "model", "Gap"]].rename(
                columns={"target": "Observed", "model": "Forecast value"}
            ),
            euros,
        )
        st.caption(
            "Cohort identifies the first year a policy appears in the data. The file begins in 2022, so some policies may be older. No distribution channel is recorded."
        )
    with d:
        st.write("**Predicted and observed persistence by model decile**")
        fig = px.line(
            cal,
            x="band",
            y=["Observed", "Model", "Reference"],
            markers=True,
            labels={
                "band": "Lowest to highest predicted persistence",
                "value": "Active after one year",
            },
        )
        chart(fig.update_xaxes(dtick=1).update_yaxes(tickformat=".0%"))
        table(
            cal.rename(columns={"band": "Decile"}),
            {k: "{:.1%}" for k in ["Model", "Reference", "Observed"]},
        )
        st.caption(
            "The same ten groups are used for both forecasts. The calibration gap averages their absolute rate errors, weighted by policy count."
        )


def scorecards(metrics, cards, chart):
    results = composites(metrics)
    st.subheader("2 · Which decision can the model support?")
    st.write(
        "Each score compares the model with the selected benchmark. **50 means parity** on a 0–100 scale. Higher scores favour the model. These are comparison points, not percentages of accuracy."
    )
    cards(
        *[
            (name, f"{v:.1f} / 100", desc)
            for (name, v), desc in zip(
                results.items(),
                ["Balanced weights", "70% on group errors", "40% on value ranking"],
            )
        ]
    )
    rank = metrics.loc["Value concordance"]
    if rank.Model < rank.Reference:
        render_insight(
            f"Keep individual outreach in a controlled pilot. The model orders {rank.Model:.1%} of comparable pairs correctly versus {rank.Reference:.1%} for the benchmark. Better group forecasts cannot establish who will respond to a call."
        )
    profile = st.radio("Inspect a decision", list(PROFILES), horizontal=True)
    weights = pd.Series(PROFILES[profile], index=METRICS, dtype=float)
    with st.expander("Adjust weights and test sensitivity"):
        st.caption(
            "Enter relative importance in points. The app converts your choices to weights totaling 100%. Presets above stay fixed."
        )
        cols = st.columns(2)
        for j, key in enumerate(METRICS):
            weights[key] = cols[j % 2].number_input(
                key, 0, 100, int(weights[key]), 5, key=f"{profile}_{j}"
            )
    if weights.sum() == 0:
        st.info("Choose at least one positive weight to calculate your comparison.")
        return
    weights /= weights.sum()
    totals = metrics.Score * weights
    delta = (metrics.Score - 50) * weights
    st.write(
        f"**{profile} · {totals.sum():.1f} points**  ({delta.sum():+.1f} versus parity)"
    )
    st.caption(
        "The chart isolates each metric’s contribution above or below 50. Weights are illustrative business priorities and can be changed before comparing models."
    )
    plot = (
        delta.rename("Points").rename_axis("Metric").reset_index().sort_values("Points")
    )
    f = px.bar(
        plot,
        x="Points",
        y="Metric",
        orientation="h",
        text_auto="+.2f",
        labels={"Points": "Weighted points relative to parity"},
    )
    f.update_traces(
        marker_color=[THEME["rose"] if v < 0 else THEME["accent"] for v in plot.Points],
        textposition="outside",
        cliponaxis=False,
    )
    pad = max(0.5, plot.Points.abs().max() * 0.24)
    f.update_xaxes(
        range=[min(0, plot.Points.min()) - pad, max(0, plot.Points.max()) + pad]
    )
    chart(f.update_yaxes(title=None))
    table(
        pd.DataFrame(
            {
                "Metric": METRICS,
                "Weight": weights.values,
                "Score": metrics.Score.values,
                "Weighted points": totals.values,
            }
        ),
        {"Weight": "{:.1%}", "Score": "{:.1f}", "Weighted points": "{:.2f}"},
    )
    with st.expander("Compare all three weighting profiles"):
        table(
            pd.DataFrame(PROFILES, index=METRICS).rename_axis("Metric").reset_index(),
            {k: "{:.0f}%" for k in PROFILES},
        )


def accuracy_page(technical, read, cards, chart):
    st.write(
        "**How reliable is the first year of projected policy value?** The historical test steps back one year. Forecasts made from the 2023 snapshot can be compared with 2024 status and contribution. The example policy from the current scoring sample is outside this historical assessment."
    )
    st.caption(
        "Fixed historical backtest · 15% operating expense · 8% commission · 5% discount. Sidebar scenarios do not change this test. This page evaluates the component model across the full portfolio. Early LTV uses separate exposure groups and survival calibration, so its scores are specific to that study."
    )
    baseline = st.radio("Compare with", BASELINES, index=1, horizontal=True)
    st.caption(
        "The benchmark keeps each policy’s annual premium and uses average loss cost and persistence learned from 2022 snapshots, "
        + (
            "separately for each coverage."
            if baseline == BASELINES[1]
            else "pooled across the book."
        )
    )
    metrics, cells, covers, cal, details, total = backtest(
        baseline, read("holdout.parquet"), read("clv_benchmarks.csv")
    )
    model = details.iloc[0]
    cards(
        ("Policies", f"{int(cells.Policies.sum()):,}", "2024 holdout"),
        ("Forecast", amount(model.Total), "Discounted contribution"),
        ("Observed proxy", amount(total), "Active at year end"),
        ("Forecast gap", amount(model.Gap), f"{model.Bias:+.2%} of premium"),
    )
    st.write(
        "The target counts discounted contribution on policies still active at year-end. Cancelled policies receive zero even if they earned partial-year premium or incurred claims. This tests the continuation assumption and excludes those interim cash flows."
    )
    diagnostics(metrics, cells, covers, cal, details, chart)
    scorecards(metrics, cards, chart)
    with st.expander("How to read the scores and their limits", expanded=technical):
        st.markdown(Path("docs/CLV_Accuracy.md").read_text(encoding="utf8"))
    if technical:
        with st.expander("Backtest implementation"):
            st.code(
                Path("src/clv_validation.py").read_text(encoding="utf8"),
                language="python",
            )
