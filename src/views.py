import json
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from utils.ui import render_kpi_card, render_insight, render_contact_card
from utils.theme import THEME
from src.economics import value, optimize, scenarios
from src.trial import sample_size
from src.monitor import alerts
from src import walkthrough as guide
from src.presentation import table, label, projection_table
from src.vehicle_summary import INDICES


PREMIUM_COLORS = {
    "TP": "#496B86",
    "TPG": "#91B8C4",
    "CC": "#54988B",
    "COMP_E": "#E1BC82",
    "COMP_N": "#BB796C",
}


@st.cache_data
def read(name):
    p = Path("artifacts") / name
    if name.endswith(".parquet"):
        return pd.read_parquet(p)
    if name.endswith(".json"):
        return json.loads(p.read_text())
    return pd.read_csv(p)


def cards(*items):
    for col, item in zip(st.columns(len(items)), items):
        with col:
            render_kpi_card(*item)


def chart(fig, height=340):
    fig.update_xaxes(automargin=True, title_standoff=8)
    fig.update_yaxes(automargin=True, title_standoff=8)
    fig.update_layout(
        height=height, margin=dict(t=58, b=52, r=26, l=64), legend_title_text=""
    )
    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        config={"displaylogo": False, "responsive": True},
    )


def eur(v):
    return f"€{v:,.0f}" if v >= 0 else f"−€{-v:,.0f}"


def histogram(d, k, group):
    st.subheader(f"{label(k)} distribution by {label(group).lower()}")
    plot = d.dropna(subset=[k]).copy()
    if k in ["ltv", "annual", "losses", "vehicle", "cost"]:
        series = plot[k]
        low, high = series.quantile([0.01, 0.99])
        if low < high and not st.toggle("Show full range", key=f"full_{group}_{k}"):
            mask = series.between(low, high)
            plot = plot[mask]
            st.caption(
                f"1st–99th percentile · {eur(low)} to {eur(high)}. {int((~mask).sum()):,} observations outside the range are hidden in this chart only. All financial calculations include the tails."
            )
        elif len(series):
            st.caption(f"Full range · {eur(series.min())} to {eur(series.max())}.")
    if group == "year":
        plot["year"] = plot.year.astype(str)
    f = px.histogram(
        plot,
        x=k,
        color=group,
        color_discrete_map=PREMIUM_COLORS if (k, group) == ("annual", "cover") else None,
        nbins=45,
        barmode="overlay" if group == "year" else "relative",
        opacity=0.65 if group == "year" else 1,
        labels={k: label(k), group: label(group)},
    )
    if k in ["annual", "vehicle", "losses", "ltv", "cost"]:
        f.update_xaxes(tickprefix="€", tickformat=",.0f")
    if k == "prob":
        f.update_xaxes(tickformat=".0%")
    chart(f.update_yaxes(title="Policies", tickformat=","))


def compare(res):
    # Merge only when the two rankings have the same economic outcomes.
    res = res.copy()
    pair = res.set_index("Strategy").loc[["Value", "Net profit"]]
    if pair.Contacts.max() > 0 and np.allclose(
        pair.iloc[0], pair.iloc[1], equal_nan=True, rtol=0, atol=1e-7
    ):
        res = res[res.Strategy != "Value"].copy()
        res.loc[res.Strategy == "Net profit", "Strategy"] = "Value & profit (tie)"
        st.caption(
            "Value and net profit tie. Both strategies deliver the same renewals, spend and net contribution."
        )
    elif not res.Contacts.any():
        st.info(
            "No contacts fit the current budget and capacity. All strategies return €0."
        )
        return
    f = px.bar(
        res,
        x="Profit",
        y="Strategy",
        orientation="h",
        text_auto=",.0f",
        labels={"Profit": "Incremental profit (€)"},
    )
    f.update_yaxes(title=None)
    f.update_xaxes(tickformat=",.0f")
    f.update_traces(
        marker_color=[THEME["rose"] if p < 0 else THEME["accent"] for p in res.Profit]
    )
    chart(f, 350)


def cloud(x):
    sample = x.sample(min(1600, len(x)), random_state=42)
    f = px.scatter(
        sample,
        x="churn",
        y="conditional",
        color="cover",
        opacity=0.65,
        hover_data={
            "id": True,
            "gain": ":,.2f",
            "churn": ":.1%",
            "conditional": ":,.0f",
        },
        labels={
            "id": "Policy ID",
            "gain": "Net gain (€)",
            "cover": "Coverage",
            "churn": "Cancellation risk proxy",
            "conditional": "Conditional value (€)",
        },
    )
    f.update_xaxes(tickformat=".0%")
    f.add_hline(y=0, line_dash="dot")
    f.add_vline(x=x.churn.median(), line_dash="dot")
    chart(f, 350)


def local(index, task, technical):
    row = read(task + ".parquet").loc[index]
    base = row.pop("base")
    row = row.sort_values(key=abs, ascending=False)
    st.subheader(f"What drives this policy’s {label(task).lower()} estimate?")
    if not technical:
        top = row.head(4)
        drivers = pd.DataFrame(
            {
                "Factor": [label(k) for k in top.index],
                "Direction": [
                    "Raises estimate" if v > 0 else "Lowers estimate" for v in top
                ],
                "Relative influence": top.abs().to_numpy()
                / max(row.abs().sum(), 1e-12),
            }
        )
        table(drivers, {"Relative influence": "{:.1%}"})
        st.caption(
            "Share of total absolute model influence for this policy. Direction compares each feature with its training average. These associations do not establish cause."
        )
        return
    f = go.Figure(
        go.Waterfall(
            x=["Base"] + list(row.index) + ["Prediction"],
            y=[base] + row.tolist() + [0],
            measure=["absolute"] + ["relative"] * len(row) + ["total"],
            increasing_marker_color=THEME["accent"],
            decreasing_marker_color=THEME["rose"],
            totals_marker_color=THEME["accent_2"],
        )
    )
    f.update_yaxes(title="Log odds" if task == "renewal" else "Log mean")
    chart(f)
    st.caption(
        "Exact linear SHAP on the link scale. The baseline is the training mean linear predictor. Severity is before the zero-cost adjustment."
    )


def vehicle_explorer():
    summary = read("vehicle_summary.csv")
    metric = st.selectbox("Relative index", INDICES)
    dim = st.radio(
        "Compare by",
        ["Power", "Body"],
        format_func={"Power": "Power type", "Body": "Body style"}.get,
        horizontal=True,
    )
    df = summary[summary.Dimension == dim].dropna(subset=[metric]).copy()
    df["Year"] = df.Year.astype(int)
    if dim == "Body":
        df["Group"] = df.Group.replace(
            {
                "4D": "4–5 doors",
                "2D": "2–3 doors",
                "PU": "Pickup",
                "WGN": "Wagon",
                "VAN": "Van",
            }
        )
    lo, hi = int(df.Year.min()), int(df.Year.max())
    yr = st.slider("Model years", lo, hi, (2018, hi))
    groups = st.multiselect("Vehicle groups", sorted(df.Group.unique()))
    df = df[df.Year.between(*yr)]
    if groups:
        df = df[df.Group.isin(groups)]
    st.caption(
        "IBC 2026 · 100 represents the category average. Theft and accident benefits measure claim frequency. Other indices measure cost per vehicle. Each point is an unweighted median of at least five published vehicle rows."
    )
    if not df.empty:
        st.subheader(f"{metric} index by model year")
        fig = px.line(
            df,
            x="Year",
            y=metric,
            color="Group",
            markers=True,
            hover_data={metric + " rows": True},
            labels={metric: "Relative index", metric + " rows": "Vehicle rows"},
        )
        fig.add_hline(y=100, line_dash="dot", line_color=THEME["muted"])
        chart(
            fig.update_xaxes(
                tickformat="d", dtick=max(1, int(np.ceil((yr[1] - yr[0]) / 8)))
            ),
            420,
        )
        last = df.Year.max()
        high = df[df.Year == last].nlargest(1, metric).iloc[0]
        render_insight(
            f"For {last} models, {high.Group} had the highest median in this selection ({high[metric]:.1f} across {int(high[metric+' rows']):,} vehicle rows). The index describes published vehicles. It does not measure the effect of choosing a vehicle type."
        )
        table(
            df.sort_values(["Year", metric], ascending=False)[
                ["Year", "Group", metric, metric + " rows"]
            ].rename(
                columns={metric: "Median index", metric + " rows": "Vehicle rows"}
            ),
            {"Median index": "{:.1f}"},
        )
    else:
        st.info(
            "No group meets the five-row minimum. Widen the model years or clear the group filter."
        )
    if Path("data/vehicles.parquet").is_file():
        with st.expander("Explore individual makes and models"):
            v = read("../data/vehicles.parquet")
            make = st.multiselect("Make", sorted(v.Make.unique()))
            v = v[v.Year.between(*yr)].dropna(subset=[metric])
            if make:
                v = v[v.Make.isin(make)]
            if groups:
                if dim == "Body":
                    v = v.assign(
                        Body=v.Body.replace(
                            {
                                "4D": "4–5 doors",
                                "2D": "2–3 doors",
                                "PU": "Pickup",
                                "WGN": "Wagon",
                                "VAN": "Van",
                            }
                        )
                    )
                v = v[v[dim].isin(groups)]
            if len(v):
                table(
                    v.nlargest(100, metric)[
                        ["Year", "Make", "Model", "Power", "Body", metric]
                    ],
                    {metric: "{:.1f}"},
                )
            else:
                st.info("No matching vehicles for this selection.")


def market():
    a, b, c = st.tabs(["Ontario experience", "Vehicle risk", "Future loss trends"])
    with a:
        d = read("ontario.csv")
        k = st.selectbox("Coverage", d.Coverage.unique(), index=11)
        s = d[d.Coverage == k]
        r = s.iloc[-1]
        cards(
            ("Earned per vehicle", f"CA${r.Premium:,.0f}", "2025"),
            (
                "Loss per vehicle",
                f"CA${r['Loss cost']:,.0f}",
                "Including adjustment expenses",
            ),
            ("Loss ratio", f"{r['Loss ratio %']:.0f}%", k),
        )
        st.subheader("Premium and loss cost per vehicle")
        chart(
            px.line(
                s,
                x="Year",
                y=["Premium", "Loss cost"],
                markers=True,
                labels={"value": "CAD per earned vehicle"},
            ).update_xaxes(dtick=1)
        )
        growth = s[["Premium", "Loss cost"]].pct_change().iloc[-1]
        render_insight(
            f"From 2024 to 2025, average premium changed {growth.iloc[0]:+.1%} and loss cost changed {growth.iloc[1]:+.1%}."
        )
        a1, a2 = st.tabs(["Per vehicle", "Industry totals"])
        with a1:
            table(
                s[["Year", "Premium", "Loss cost", "Loss ratio %"]],
                {"Premium": "CA${:,.2f}", "Loss cost": "CA${:,.2f}"},
            )
        with a2:
            table(
                s[
                    [
                        "Year",
                        "Earned vehicles",
                        "Claims",
                        "Written CAD",
                        "Earned CAD",
                        "Loss + LAE",
                    ]
                ],
                {k: "CA${:,.0f}" for k in ["Written CAD", "Earned CAD", "Loss + LAE"]},
            )
        st.subheader("Which coverages face pressure?")
        chart(
            px.bar(
                d.query("Year==2025 and Coverage!='Total'").sort_values("Loss ratio %"),
                x="Loss ratio %",
                y="Coverage",
                orientation="h",
            )
        )
        st.caption(
            "GISA AUTO1005-ON 2025 · Ontario private passenger excluding farmers. Coverage groups overlap. Pandemic disruptions affect 2021."
        )
        st.write("Industry financial results · AUTO9501-ON, a separate accounting view")
        table(read("income.csv"))
        st.markdown(
            "[GISA exhibits and definitions](https://www.gisa.ca/StatisticalInformation)"
        )
    with b:
        vehicle_explorer()
        st.markdown(
            "[IBC How Cars Measure Up](https://www.ibc.ca/insurance-basics/auto/how-cars-measure-up)"
        )
    with c:
        st.subheader("Ontario loss trend ranges by coverage")
        d = read("trend.csv")
        d["Recent trend %"] = [1.1, 0.9, 4.1, 2.9, 5.1, 2.6]
        st.caption(
            "FSRA reports 2.6% combined in the recent trend column. The stress model uses the 2.65% midpoint of the prospective bounds. Collision was 8.6% before October 2023 and 2.9% over the subsequent two years."
        )
        chart(
            px.bar(
                d,
                x="Coverage",
                y=["Low %", "High %"],
                barmode="group",
                labels={"value": "Annual trend (%)"},
            )
        )
        table(d)
        st.write(
            "The combined range anchors the scenarios. Its midpoint is a modelling assumption. Coverage trends do not transfer directly to Spanish policies."
        )
        st.markdown(
            "[FSRA Ontario annual review · December 2025 data, Appendix 2](https://www.fsrao.ca/industry/auto-insurance/regulatory-framework/guidance-auto-insurance/ontario-private-passenger-automobile-annual-review-based-industry-data-december-31-2025)"
        )


def data_view(i, x, t, technical):
    a = read("audit.json")
    if i == 2:
        cards(
            ("Policy-years", f"{a['rows']:,}", "47 source fields"),
            ("Policies", f"{a['policies']:,}", "Spanish auto · 2022–24"),
            ("Duplicate rows", str(a["duplicates"]), "Unique ID and year"),
        )
        st.write(
            "Each record represents a policy in one calendar year. The following year reveals the claims incurred and whether each policy remained active."
        )
        stages = read("stages.csv")
        st.subheader("Which policies have observable outcomes?")
        stages.loc[stages.matched == 0, ["matched", "continued"]] = np.nan
        table(stages[["year", "original", "eligible", "matched", "continued"]])
        st.caption(
            "2024 has no following year. These policies are available for scoring and excluded from outcome evaluation. Policies need positive exposure and premium to qualify."
        )
        st.subheader("Financial reconciliation")
        table(
            stages[
                ["year", "EUR_total", "EUR_eligible", "losses_total", "losses_eligible"]
            ]
        )
        render_insight(
            f"All historical totals reconcile to the source within €0.01. The frequency estimate includes {a['zero_loss_claim_rows']:,} records with reported claims and no incurred loss."
        )
        if technical:
            with st.expander("Source sample and validation checks"):
                raw = read("source_sample.csv")
                table(
                    raw[
                        [
                            "insured_id",
                            "year",
                            "policy_type",
                            "policy_status",
                            "total_claims",
                            "total_incurred",
                        ]
                    ]
                )
                st.json(a)
                st.code(Path("sql/diagnostics.sql").read_text(), language="sql")
                st.code(Path("sql/cohort.sql").read_text(), language="sql")
                table(x[["id", "cover", "annual", "claims", "cost", "prob"]].head(8))
    elif i == 3:
        d = read("portfolio.csv")
        opts = st.multiselect("Coverage filter", d.policy_type.unique())
        if opts:
            d = d[d.policy_type.isin(opts)]
        cards(
            ("Exposed years", f"{d.total_exposure.sum():,.0f}", "All observed periods"),
            (
                "Reported claims",
                f"{d.total_claims.sum():,}",
                "Including zero-cost rows",
            ),
            ("Incurred", eur(d.total_incurred.sum()), "Paid plus reserves"),
        )
        s = d.groupby(["year", "policy_type"]).sum(numeric_only=True).reset_index()
        s["Frequency"] = s.total_claims / s.total_exposure
        s["Severity"] = s.total_incurred / s.total_claims
        s["Loss ratio"] = s.total_incurred / s.total_premium
        s["Combined proxy"] = s["Loss ratio"] + t.expense + t.commission
        s["Contribution"] = (
            s.total_premium * (1 - t.expense - t.commission) - s.total_incurred
        )
        s["Loss cost"] = s.total_incurred / s.total_exposure
        s["Premium per year"] = s.total_premium / s.total_exposure
        s["Active share"] = (
            d[d.policy_status == "A"].groupby(["year", "policy_type"]).rows.sum().values
            / s.rows
        )
        k = st.selectbox(
            "Measure",
            [
                "Loss ratio",
                "Frequency",
                "Severity",
                "Loss cost",
                "Premium per year",
                "Active share",
                "Combined proxy",
                "Contribution",
                "rows",
            ],
            format_func=label,
        )
        st.subheader(f"{label(k)} by coverage and year")
        chart(
            px.bar(
                s,
                x="year",
                y=k,
                color="policy_type",
                barmode="group",
                labels={k: label(k), "year": "Year", "policy_type": "Coverage"},
            )
            .update_yaxes(
                tickformat=(
                    ".0%"
                    if k in ["Loss ratio", "Combined proxy", "Active share"]
                    else None
                )
            )
            .update_xaxes(dtick=1)
        )
        tabs = st.tabs(["Profitability", "Claims", "Portfolio size"])
        for tab, cols in zip(
            tabs,
            [
                ["Premium per year", "Loss ratio", "Combined proxy", "Contribution"],
                ["total_claims", "Frequency", "Severity", "Loss cost"],
                ["rows", "total_exposure", "total_premium", "Active share"],
            ],
        ):
            with tab:
                table(s[["year", "policy_type"] + cols])
        st.caption(
            "Full book including cancellations. Premium is a source total, used as an earned proxy. Active share includes new business. Compare mix before interpreting trends."
        )
        h = read("holdout.parquet")
        if opts:
            h = h[h.cover.isin(opts)]
        st.subheader("2023 active cohort · next-year outcomes")
        table(
            h.groupby(["cover", "tenure"])
            .agg(
                Policies=("id", "size"),
                Persistence=("actual", "mean"),
                Annual=("annual", "mean"),
                Claims=("actual_count", "sum"),
                Losses=("actual_loss", "sum"),
            )
            .reset_index()
        )
        ranked = h.sort_values("actual_loss", ascending=False)
        concentration = pd.DataFrame(
            {
                "Policy share": np.arange(1, len(h) + 1) / len(h),
                "Loss share": ranked.actual_loss.cumsum().to_numpy()
                / ranked.actual_loss.sum(),
            }
        )
        st.subheader("Share of losses concentrated in the costliest policies")
        chart(
            px.line(
                concentration.iloc[:: max(1, len(h) // 500)],
                x="Policy share",
                y="Loss share",
            )
            .update_xaxes(tickformat=".0%")
            .update_yaxes(tickformat=".0%")
        )
        st.caption(
            "Ordered by realized loss, largest first. This describes tail concentration after outcomes arrive."
        )
    else:
        guide.targets(read, x)
        st.caption(
            "Inputs come from the snapshot. Future claims, premiums, status and exposure are reserved for evaluation. Policy IDs only link records."
        )
        k = st.selectbox(
            "Available feature",
            [
                "annual",
                "age",
                "vehicle",
                "claims",
                "losses",
                "exposure",
                "bonus",
                "payment",
                "fuel",
            ],
            format_func=label,
        )
        histogram(x, k, "cover")
        table(
            x[["premium", "exposure", "annual", "claims", "losses", "cover"]].head(10)
        )
        st.caption(
            "Annual proxy = total premium ÷ exposure. Short periods can distort this proxy. Age refers to vehicle age. Driver age and geography are excluded."
        )
        if technical:
            st.markdown(Path("docs/Data_Dictionary.md").read_text(encoding="utf8"))


def models(i, technical):
    task = (
        "renewal"
        if i == 6
        else st.radio("Target", ["cost", "frequency", "severity"], horizontal=True)
    )
    if i == 6:
        st.write(
            "Among active policies, predict active status one calendar year later. Cancellations combine multiple reasons. Exact expiry, voluntary churn and offer acceptance are unavailable."
        )
    else:
        st.write(
            "The expected number of claims and their average size determine the annual claims budget for each policy."
            if not technical
            else "Annual cost = reported claims per exposed year × incurred euros per reported claim. Gamma fits positive policy averages weighted by count. A training count share adjusts for zero-cost rows."
        )
    m = read("metrics.csv")
    subset = m[m.task == task]
    split = st.selectbox("Evaluation", ["holdout", "validation", "train"])
    report = subset[subset.split == split].dropna(axis=1, how="all")
    metric = "Brier" if i == 6 else "deviance"
    fmt = (
        {"actual": "{:.1%}", "predicted": "{:.1%}"}
        if i == 6
        else {
            k: ("{:.3f}" if task == "frequency" else "€{:,.2f}")
            for k in ["actual", "predicted", "MAE", "RMSE"]
        }
    )
    table(report[["model", "actual", "predicted", "ratio", metric]], fmt)
    if technical:
        with st.expander("Additional validation metrics"):
            table(
                report[
                    ["model", "n", "ms"]
                    + [k for k in ["MAE", "RMSE", "AUC", "churn_AP"] if k in report]
                ],
                fmt,
            )
            if i == 6:
                table(report[["model", "logloss", "precision10", "recall10"]])
    st.caption(
        "Forecast / actual compares portfolio totals. Lower prediction error is better. GLM refers to the generalized linear model for the selected target."
    )
    h = read("holdout.parquet")
    st.subheader(f"2024 · Predicted and observed {label(task).lower()} by risk group")
    seg = st.selectbox("Coverage segment", ["All"] + sorted(h.cover.unique()))
    if seg != "All":
        h = h[h.cover == seg].copy()
    if task == "severity":
        h = h[h.actual_loss > 0].copy()
    p = {
        "renewal": "prob",
        "cost": "cost",
        "frequency": "frequency",
        "severity": "severity",
    }[task]
    h["pred"] = h[p]
    h["obs"] = h[
        dict(
            renewal="actual",
            frequency="actual_count",
            severity="actual_loss",
            cost="actual_loss",
        )[task]
    ]
    if task == "renewal":
        h["weight"] = 1.0
    if task == "severity":
        h["weight"] = h.actual_count
        h["pred"] /= read("diagnostics.json")["paid"]
    h["pred"] *= h.weight
    s = h.groupby(pd.qcut(h[p].rank(method="first"), 10, labels=False) + 1)[
        ["pred", "obs", "weight"]
    ].sum()
    s.index.name = "Decile"
    for col in ["pred", "obs"]:
        s[col] /= s.weight
    chart(
        px.line(
            s.reset_index().rename(columns={"pred": "Predicted", "obs": "Observed"}),
            x="Decile",
            y=["Predicted", "Observed"],
            markers=True,
            labels={
                "value": label(task),
                "Decile": "Group ranked from lowest to highest estimate",
            },
        ).update_yaxes(
            tickformat=".0%" if i == 6 else ".2f" if task == "frequency" else ",.0f",
            tickprefix="€" if task in ("cost", "severity") else "",
        )
    )
    if i == 6:
        s["Captured cancellations"] = ((1 - s.obs) * s.weight).cumsum() / (
            (1 - s.obs) * s.weight
        ).sum()
        s["Lift"] = s["Captured cancellations"] / (s.index / 10)
        table(s.reset_index(), {"Lift": "{:.2f}×"})
        st.write(
            "Logistic regression ranked policies slightly better during validation. Ranking weakened on the following year. Check that predicted renewal rates agree with observed rates before using them for a pilot."
        )
    else:
        st.write(
            "The two-part GLM had the lowest validation cost deviance. Boosted frequency was close. Separate models make claim count and size errors visible."
        )
        diag = read("diagnostics.json")
        cards(
            (
                ("Dispersion", f"{diag['dispersion']:.2f}", "Count variance diagnostic")
                if technical
                else ("Claim-free", f"{diag['zero']:.1%}", "Full holdout")
            ),
            ("Top 1% loss share", f"{diag['tail_share']:.1%}", "Full holdout"),
            ("Cap impact", eur(diag["cap_impact"]), "Full holdout"),
        )
        if technical:
            st.json(diag)
        st.caption(
            "Tail share measures the top 1% of policy rows. Cap impact is euros removed at €25,000 per row. No cap is applied. Excess zeros and dispersion above one limit Poisson uncertainty estimates."
        )
    st.caption(
        "Performance is measured on existing policies carried forward into 2024. Renewal is estimated from annual policy status."
        if not technical
        else "2022 snapshots split by ID 80/20 for development. Final test uses 2023 snapshots and 2024 outcomes. 40,379 test IDs also appear in training. This tests recurring business."
    )


def decision(i, x, d, path, res, z, t, pages, technical):
    r = res.iloc[-1]
    if i in (0, 10):
        cards(
            ("Eligible policies", f"{len(x):,}", "2024 active sample"),
            ("Loss ratio", f"{x.cost.sum()/x.annual.sum():.1%}", "Annual estimate"),
            ("Persistence", f"{x.prob.mean():.1%}", "Renewal proxy"),
            ("Net gain", eur(r.Profit), "Outreach scenario"),
        )
        render_insight(
            f"A pilot of {len(z):,} calls would cost {eur(r.Spend)}. Assuming a {100*t.uplift:.2f} percentage point increase in renewal probability, the model projects {r.Renewals:.1f} additional renewals. Targeting by cancellation risk alone would yield {eur(res.Profit.iloc[1])}."
            if len(z)
            else "Hold the outreach budget. No calls meet the current constraints and positive-value rule."
        )
        if len(z) and abs(r.Profit - res.Profit.iloc[2]) < 0.01 and i == 10:
            st.caption(
                "With uniform uplift and equal call costs, ranking by value gives the same profit when the probability cap and the positive-gain rule do not change the selection."
            )
        st.caption(
            "Scenario only · No measured treatment effect. All policies keep normal service. Adjust the scenario in the sidebar."
        )
    if i == 0:
        with st.container(horizontal=True):
            for j, name in [
                (3, "Portfolio"),
                (5, "Models"),
                (15, "CLV accuracy"),
                (9, "Stress test"),
                (10, "Optimize budget"),
                (11, "Policy detail"),
            ]:
                st.page_link(pages[j], label=name, icon=":material/arrow_outward:")
        a, b = st.columns(2)
        with a:
            st.subheader("Value at risk")
            st.caption(
                "Each dot represents a policy. The dotted lines mark median cancellation risk and zero conditional value."
            )
            cloud(x)
        with b:
            st.subheader("Outreach strategies")
            compare(res)
    if i in (0, 9):
        paths = scenarios(d, t)
        st.subheader("Portfolio value under market stress")
        focus = (
            paths[
                paths.Scenario.isin(
                    ["Baseline", "Selected", "Adverse", "Claims improvement"]
                )
            ]
            if i == 0
            else paths
        )
        same = focus[
            (focus.Scenario != "Selected")
            & np.isclose(focus.Growth, t.growth, rtol=0, atol=1e-10)
            & np.isclose(focus.Trend, t.trend, rtol=0, atol=1e-10)
        ]
        if not same.empty:
            focus = focus[focus.Scenario != "Selected"]
            st.caption(
                f"Your selection matches {same.Scenario.iloc[0]}. One line represents both. Change premium growth or loss trend in the sidebar to compare a custom path."
            )
        if t.horizon == 1:
            st.info(
                "All scenarios start at the same value. Select three or five years to see the effect of growth."
            )
            focus = focus[focus.Scenario == "Baseline"]
        chart(
            px.line(
                focus,
                x="Year",
                y="Cumulative PV",
                color="Scenario",
                markers=True,
                labels={"Cumulative PV": "Discounted contribution (€)"},
            ).update_xaxes(dtick=1)
        )
        s = paths.groupby("Scenario").last().reset_index()
        if not same.empty:
            s = s[s.Scenario != "Selected"]
        adverse = s.loc[s.Scenario == "Adverse", "Cumulative PV"].item()
        st.write(
            f"Over {t.horizon} {'year' if t.horizon==1 else 'years'} the selected portfolio is worth {eur(x.ltv.sum())} before outreach. The adverse path yields {eur(adverse)}."
        )
        if i == 9:
            table(
                s[
                    [
                        "Scenario",
                        "Trend",
                        "Growth",
                        "Cumulative PV",
                        "Negative",
                        "NewlyNegative",
                    ]
                ]
            )
            st.caption(
                "Each case replaces premium growth and the loss trend. Repair uses 30% collision at 11%. Theft uses 15% comprehensive at 10.2% as a broad proxy. Other costs grow at 2.65%. Shares are hypothetical. Newly negative is relative to baseline."
            )
            stress = value(d, replace(t, trend=0.069, growth=0.01))[0]
            changed = optimize(stress, t)[1]
            st.write(
                f"{len(z.index.difference(changed.index)):,} selected calls drop out under the adverse scenario. {len(changed):,} calls remain eligible for selection within budget."
            )
    if i == 8:
        guide.valuation(d, x, t)
        cards(
            ("Conditional", eur(x.conditional.mean()), "Mean if renewed"),
            ("Before renewal", eur(x.ltv.mean()), "Mean discounted value"),
            ("Negative value", f"{(x.ltv<0).mean():.1%}", "At selected horizon"),
        )
        histogram(x, "ltv", "cover")
        projection_table(path)
        st.caption(
            "Premium, cost, contribution and value if renewed are per policy. Expected and cumulative values are portfolio totals. The first year assumes the policy renews."
        )
        segments = (
            x.groupby(
                [
                    "cover",
                    pd.qcut(x.annual, 4, labels=["Q1", "Q2", "Q3", "Q4"]).rename(
                        "Premium band"
                    ),
                ]
            )
            .agg(
                Policies=("id", "size"),
                Profit=("ltv", "sum"),
                Average=("ltv", "mean"),
                Persistence=("prob", "mean"),
            )
            .reset_index()
        )
        table(segments)
        st.caption(
            "Value before renewal weights each policy’s conditional value by its probability of remaining active."
        )
        st.write(
            "The projection holds future persistence constant after the selected shift. It excludes acquisition costs already spent. Five-year outcomes are unobserved."
        )
    if i == 10:
        policy = guide.example(x)
        st.subheader(f"Policy {int(policy.id)} · Is an extra call worthwhile?")
        st.write(
            f"A call only creates value if it changes the renewal decision. Each additional renewal is worth the conditional value (€{policy.conditional:,.2f}). At {policy.delta*100:.2f} percentage points of assumed uplift, the expected benefit is €{policy.delta*policy.conditional:,.2f} before the €{t.fee:,.2f} call cost."
        )
        reason = (
            "This policy qualifies for the proposed pilot."
            if policy.name in z.index
            else "This policy remains on standard service under the current eligibility, budget and capacity rules."
        )
        st.write(f"**Expected net gain on this call is €{policy.gain:,.2f}.** {reason}")
        st.caption(
            "The backtest found weaker individual ranking than the coverage benchmark. The call list is a hypothesis for a randomized pilot. Only a comparison with usual service can establish incremental profit."
        )
        st.subheader("Net contribution by outreach strategy")
        compare(res)
        a, b = st.tabs(["Campaign results", "Budget efficiency"])
        with a:
            table(
                res[
                    [
                        "Strategy",
                        "Contacts",
                        "Spend",
                        "Renewals",
                        "Contribution",
                        "Profit",
                    ]
                ]
            )
        with b:
            table(res[["Strategy", "ROI", "CPA", "LossRatio", "Unused", "NextROI"]])
        st.caption(
            "Cost per renewal uses incremental renewals. Next call ROI is unavailable at the capacity limit. Other strategies spend up to the limit even for negative returns."
        )
        y = x[(x.gain > 0) & (x.delta > 0) & (x.conditional > 0)].sort_values(
            "gain", ascending=False
        )
        if len(y):
            y = y.assign(
                Contacts=np.arange(1, len(y) + 1),
                Profit=y.gain.cumsum(),
                Marginal=y.gain / t.fee,
            )
            y["Spend"] = y.Contacts * t.fee
            axis = st.radio("Constraint", ["Spend", "Contacts"], horizontal=True)
            st.subheader("Cumulative profit from prioritized calls")
            chart(
                px.line(
                    y,
                    x=axis,
                    y="Profit",
                    labels={"Profit": "Net profit (€)", "Spend": "Spend (€)"},
                ).add_vline(
                    x=t.budget if axis == "Spend" else t.capacity, line_dash="dot"
                )
            )
            st.subheader("Return on the next call")
            chart(
                px.line(
                    y,
                    x=axis,
                    y="Marginal",
                    labels={"Marginal": "Next call ROI", "Spend": "Spend (€)"},
                ).update_yaxes(tickformat=".0%")
            )
        st.subheader("Break-even uplift")
        st.caption(
            "Each cell shows the minimum increase in renewal probability to cover one call. Darker cells require a larger increase."
        )
        vals = np.array([50, 100, 200, 400, 800])
        fees = np.unique([4, 8, 12, 16, t.fee])
        chart(
            px.imshow(
                fees[:, None] / vals,
                x=[f"€{i}" for i in vals],
                y=[f"€{i}" for i in fees],
                labels={"x": "Conditional value", "y": "Fee"},
                text_auto=".1%",
                aspect="auto",
                color_continuous_scale=[THEME["soft_light"], THEME["accent"]],
            )
            .update_layout(coloraxis_showscale=False)
            .update_xaxes(type="category", dtick=1)
            .update_yaxes(type="category", dtick=1)
            .update_traces(
                hovertemplate="Value %{x}<br>Fee %{y}<br>Required uplift %{z:.2%}<extra></extra>"
            )
        )
        if len(z):
            table(
                z.groupby("cover")
                .agg(Calls=("id", "size"), Gain=("gain", "sum"))
                .reset_index()
            )
        st.download_button(
            "Download review list",
            z[
                ["id", "cover", "prob", "conditional", "break_even", "delta", "gain"]
            ].to_csv(index=False),
            "optional_calls.csv",
        )
    if i == 11:

        def best(s):
            return int(x.loc[s.idxmax(), "id"])

        cases = {
            "Case study policy": int(guide.example(x).id),
            "Highest gain": best(x.gain),
            "High premium with low contribution": best(x.annual - x.contribution * 2),
            "High risk with low gain": best(x.churn - x.gain.rank(pct=True)),
            "High value with low risk": best(x.ltv * x.prob),
        }
        case = st.radio("Example", list(cases) + ["Search"], horizontal=True)
        key = (
            st.selectbox("Policy ID", sorted(x.id)) if case == "Search" else cases[case]
        )
        row = x[x.id == key].iloc[0]
        st.subheader(f"Policy {key} · {row.cover}")
        cards(
            ("Frequency", f"{row.frequency:.3f}", "Claims per year"),
            ("Severity", eur(row.severity), "Per reported claim"),
            ("Loss cost", eur(row.cost), "Annual"),
            ("Persistence", f"{row.prob:.1%}", "Status proxy"),
        )
        reason = (
            "Review for optional outreach"
            if row.name in z.index
            else "Standard service only"
        )
        render_insight(
            f"{reason}. Expected net gain {eur(row.gain)} at {row.delta:.2%} incremental persistence. Conditional value {eur(row.conditional)}. "
            + (
                f"Break-even uplift {row.break_even:.2%}."
                if row.conditional > 0
                else "No positive value to recover."
            )
        )
        table(
            x.loc[
                [row.name],
                ["age", "vehicle", "fuel", "tenure", "earlier_claims", "claims"],
            ]
        )
        table(x.loc[[row.name], ["losses", "annual", "contribution", "ltv"]])
        st.caption(
            "Age is vehicle age. Tenure counts observed years. Earlier claims cover one prior calendar year when available. A positive gain may still fall outside capacity."
        )
        projection_table(value(d.loc[[row.name]], t)[1])
        local(
            row.name,
            st.selectbox(
                "Explain", ["renewal", "frequency", "severity"], format_func=label
            ),
            technical,
        )


def operations(i, x, t, technical):
    if i == 12:
        st.warning(
            "Synthetic randomized experiment · Separate from the assumed response used for budgeting."
        )
        trial = read("trial.csv")
        table(trial[["Segment", "Treated", "Controls", "ATE", "Net per assigned"]])
        if technical:
            table(trial[["Segment", "ATE", "Lower", "Upper"]])
        st.write(
            "A 1.22 percentage point persistence lift coincided with a negative mean net return in this simulated holdout. Predicting who leaves does not identify who responds."
        )
        curves = read("curves.csv")
        if technical:
            areas = []
            for method, group in curves.groupby("Method"):
                share = group.Contacts / group.Contacts.max()
                areas.append(
                    [
                        method,
                        np.trapezoid(group.Renewals, share),
                        np.trapezoid(group.Qini, share),
                    ]
                )
            table(pd.DataFrame(areas, columns=["Method", "AUUC", "Area over random"]))
            st.caption(
                "Integrate cumulative incremental renewals over the targeted fraction. Synthetic evaluation only."
            )
        k = st.radio(
            "Holdout result",
            (
                ["Renewals", "Qini", "Net value"]
                if technical
                else ["Renewals", "Net value"]
            ),
            horizontal=True,
        )
        st.subheader(f"{k} by targeting method")
        chart(px.line(curves, x="Contacts", y=k, color="Method"))
        st.caption(
            "The trial uses 40,000 simulated observations and evaluates targeting on 16,000 held-out cases. The results illustrate how a pilot could be assessed."
            if not technical
            else "40,000 simulated draws. Fit on 24,000, evaluate on 16,000. Inverse assignment weighting estimates incremental outcomes. Qini subtracts the straight-line random expectation. Intervals are approximate 95% renewal intervals."
        )
        st.subheader("Size a real pilot")
        p = st.slider("Control persistence (%)", 50, 90, 80) / 100
        mde = st.slider("Detectable increase (pp)", 0.5, 8.0, 2.0, 0.5) / 100
        power = st.radio("Power", [0.8, 0.9], horizontal=True)
        size = sample_size(p, mde, power)
        st.write(
            f"{size:,} per arm at two-sided 5% significance. Allow {int(np.ceil(size/800))} months at 800 treatment calls per month. Size the economic outcome separately."
        )
        st.write(
            "Randomize households within value and risk bands to usual service or an additional call. Track assignment and contact, complaints and opt-outs. Read persistence early. Compare intention-to-treat contribution net of expense after claims develop. Validate targeting in a fresh wave."
        )
    if i == 13:
        st.markdown(
            "**Monthly snapshot → validation → registered model → scored file → human review → outcome reconciliation**"
        )
        if technical:
            st.json(read("run.json"))
        h = read("holdout.parquet")
        ref = value(h.sample(len(x), random_state=42), t)[0]
        st.write(
            "Immediate checks · equal-sized samples from 2023 and 2024 active snapshots"
        )
        alerts_df = alerts(ref, x)
        for col in ["annual", "claims", "prob", "cost", "ltv"]:
            alerts_df["Metric"] = alerts_df.Metric.str.replace(
                "^" + col + " ", label(col) + " ", regex=True
            )
        if technical:
            table(
                alerts_df, {k: "{:.3f}" for k in ["Reference", "Current", "Tolerance"]}
            )
        else:
            drift = alerts_df[alerts_df.Metric.str.endswith(" PSI")].copy()
            drift["Metric"] = drift.Metric.str.removesuffix(" PSI")
            table(drift[["Metric", "Status", "Action"]])
            st.caption(
                "Review flags indicate a change in the distribution compared with the previous year. Check portfolio mix before changing a model."
            )
        k = st.selectbox(
            "Distribution", ["annual", "prob", "cost", "ltv"], format_func=label
        )
        histogram(pd.concat([ref, x]), k, "year")
        st.subheader("Delayed checks · 2024 outcomes")
        cards(
            (
                ("Brier", f"{((h.prob-h.actual)**2).mean():.3f}", "Status")
                if technical
                else ("Persistence", f"{h.actual.mean():.1%}", "Observed in 2024")
            ),
            (
                "Loss ratio",
                f"{h.actual_loss.sum()/h.earned.sum():.1%}",
                "Observed premium proxy",
            ),
            (
                "Predicted / actual",
                f"{(h.cost*h.weight).sum()/h.actual_loss.sum():.1%}",
                "Incurred cost",
            ),
        )
        h["expected"] = h.cost * h.weight
        h["counts"] = h.frequency * h.weight
        h["contribution"] = h.earned * (1 - t.expense - t.commission) - h.actual_loss
        delayed = (
            h.groupby("cover")
            .agg(
                predicted=("prob", "mean"),
                active=("actual", "mean"),
                forecast=("expected", "sum"),
                observed=("actual_loss", "sum"),
                predicted_count=("counts", "sum"),
                claims=("actual_count", "sum"),
                contribution=("contribution", "sum"),
            )
            .reset_index()
        )
        a, b = st.tabs(["Financial results", "Persistence and claims"])
        with a:
            table(delayed[["cover", "forecast", "observed", "contribution"]])
        with b:
            table(
                delayed[["cover", "predicted", "active", "predicted_count", "claims"]],
                {"predicted": "{:.1%}", "active": "{:.1%}"},
            )
        st.write(
            "Investigate feed errors, exposure mix and reserve maturity before retraining. Pause optional calls if financial calibration deteriorates. Real spend, incremental renewals and ROI require a randomized control ledger."
        )
    if i == 14:
        render_contact_card(Path("Cody.JPG"))
        st.write(
            "Independent Spanish portfolio study. For analyst review and voluntary service pilots only. Never use for pricing, non-renewal, denial or limits on routine service."
        )
        if not technical:
            st.markdown(Path("docs/Executive_Summary.md").read_text(encoding="utf8"))
            return
        for name in [
            "Model_Cards",
            "Business_Assumptions",
            "Architecture",
            "Data_Dictionary",
            "Project_Learning_Guide",
            "Interview_Walkthrough",
            "Technical_Interview_QA",
        ]:
            with st.expander(name.replace("_", " ")):
                st.markdown(Path("docs/" + name + ".md").read_text(encoding="utf8"))


def display(i, title, pages, technical, t, n):
    if i == 16:
        guide.overview(read, cards, chart, pages, technical, n)
        return
    if i == 0:
        st.markdown(
            """<section class="hero"><p class="eyebrow">Independent case study · Personal auto</p><h1>Auto Insurance Customer Profitability &amp; Renewal Optimization</h1><p class="hero-copy">Integrating Loss Cost, Customer Lifetime Value, Market Risk and Retention Investment Optimization</p></section>""",
            unsafe_allow_html=True,
        )
        st.write(
            "The decision is how to allocate a limited monthly service budget. Projected policy value determines the contribution at stake, while the assumed effect of a call determines how much of that value the call could recover."
        )
    else:
        st.title(title)
    if i == 18:
        from src.ltv_page import early_page

        early_page(technical, read, cards, chart)
        return
    if i == 15:
        from src.clv_page import accuracy_page

        accuracy_page(technical, read, cards, chart)
        return
    if i == 1:
        st.write(
            "Ontario reports describe how premiums, claim costs and vehicle risk have changed. This separate analysis uses Canadian data to choose stress assumptions. The Spanish policy models contain no Canadian records."
        )
        st.caption(
            "Start with industry experience, compare vehicle indices, then inspect the prospective trends used in the stress test. Canadian dollar amounts stay separate from euro projections."
        )
    if i == 9:
        st.write(
            "How sensitive is projected policy value to a change in claims inflation? Ontario trend ranges provide scenarios for the Spanish sample. The exercise does not estimate Canadian policy values."
        )
    d = read("demo.parquet").head(n)
    x, path = value(d, t)
    if i == 17:
        guide.selection(read, x, pages, technical)
        return
    res, z = optimize(x, t)
    if i in [0, 8, 9, 10, 11]:
        st.caption(
            f"{t.horizon} {'year' if t.horizon==1 else 'years'} · {t.trend:.2%} loss trend · {t.growth:.2%} premium growth · "
            + (
                f"{eur(t.budget)} budget · {100*t.uplift:.2f} pp assumed uplift · "
                if i in [0, 10, 11]
                else ""
            )
            + "Spanish policy values in EUR"
        )
        decision(i, x, d, path, res, z, t, pages, technical)
    elif i == 1:
        market()
    elif i <= 4:
        data_view(i, x, t, technical)
    elif i <= 6:
        models(i, technical)
    elif i == 7:
        task = st.selectbox(
            "Prediction", ["renewal", "frequency", "severity"], format_func=label
        )
        shap = read(task + ".parquet").head(n).drop(columns="base")
        importance = shap.abs().mean().sort_values()
        st.subheader(f"What matters most for {label(task).lower()}?")
        if not technical:
            bars = importance / importance.sum()
            f = px.bar(
                x=bars.values,
                y=[label(k) for k in bars.index],
                orientation="h",
                labels={"x": "Share of total influence", "y": ""},
            )
            chart(f.update_xaxes(tickformat=".0%"), 420)
            st.caption(
                "These shares compare the average size of each factor’s contribution to the model score. They do not measure causal effects."
            )
            st.subheader(f"Example · Policy {d.id.iloc[0]}")
            local(0, task, False)
            return
        chart(
            px.bar(
                x=importance.values,
                y=importance.index,
                orientation="h",
                labels={"x": "Mean absolute SHAP", "y": "Feature"},
            )
        )
        key = st.selectbox("Dependence", list(importance.index[::-1]))
        var = {
            "log_vehicle": "vehicle",
            "log_loss": "losses",
            "log_premium": "annual",
            "missingindicator_log_vehicle": "vehicle",
        }.get(key, key)
        if key == "missingindicator_log_vehicle":
            d = d.assign(
                vehicle=d.vehicle.isna().map({True: "Missing", False: "Available"})
            )
        st.subheader("Feature value and model contribution")
        chart(
            px.scatter(
                d.assign(SHAP=shap[key]).head(1200), x=var, y="SHAP", color="cover"
            )
        )
        local(0, task, True)
        coefs = read(task + ".csv")
        coefs.columns = ["Feature", "coefficient"]
        table(coefs)
        st.caption(
            "Example is the first eligible policy. Exponentiate coefficients for multiplicative changes in odds or mean. Standardized inputs change by one training standard deviation. These associations do not establish causes."
        )
    else:
        operations(i, x, t, technical)
    if technical:
        st.subheader("Implementation")
        file = [
            "economics",
            "market",
            "build",
            "build",
            "model",
            "train",
            "train",
            "model",
            "economics",
            "economics",
            "economics",
            "batch_score",
            "trial",
            "monitor",
            "pipeline",
        ][i]
        with st.expander("View live project source · " + file + ".py"):
            st.code(
                Path("src/" + file + ".py").read_text(encoding="utf8"),
                language="python",
            )
