import json
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from utils.ui import render_kpi_card, render_insight, render_contact_card
from utils.theme import THEME, PLOTLY_COLORWAY
from src.economics import value, optimize, scenarios
from src.trial import sample_size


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


def table(d):
    st.dataframe(d.round(4), hide_index=True, width="stretch")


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


def compare(res):
    f = px.bar(
        res,
        x="Profit",
        y="Strategy",
        orientation="h",
        text_auto=",.0f",
        labels={"Profit": "Incremental profit (€)"},
    )
    f.update_yaxes(title=None)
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
        hover_data=["id", "gain"],
        labels={
            "churn": "Cancellation risk proxy",
            "conditional": "Conditional value (€)",
        },
    )
    f.update_xaxes(tickformat=".0%")
    f.add_hline(y=0, line_dash="dot")
    f.add_vline(x=x.churn.median(), line_dash="dot")
    chart(f, 350)


def local(index, task):
    row = read(task + ".parquet").loc[index]
    base = row.pop("base")
    row = row.sort_values(key=abs, ascending=False)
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
        table(s)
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
        if Path("data/vehicles.parquet").exists():
            v = read("../data/vehicles.parquet")
            metric = st.selectbox(
                "Relative index",
                ["Theft", "Collision", "Comprehensive", "DCPD", "Accident benefits"],
            )
            yr = st.slider("Model years", 1998, 2026, (2018, 2026))
            make = st.multiselect("Make", sorted(v.Make.unique()))
            power = st.multiselect("Power type", sorted(v.Power.dropna().unique()))
            body = st.multiselect("Body style", sorted(v.Body.dropna().unique()))
            v = v[v.Year.between(*yr)].dropna(subset=[metric])
            for key, values in [("Make", make), ("Power", power), ("Body", body)]:
                if values:
                    v = v[v[key].isin(values)]
            st.caption(
                "IBC 2026 · 100 is average. Theft and accident benefits measure relative frequency. Other indices compare cost per vehicle. Blanks are suppressed. No exposure weights are provided. Medians describe workbook rows only."
            )
            if len(v):
                chart(
                    px.line(
                        v.groupby(["Year", "Power"])[metric].median().reset_index(),
                        x="Year",
                        y=metric,
                        color="Power",
                        markers=True,
                    )
                )
                table(v.sort_values(metric, ascending=False).head(100))
            else:
                st.info("No published index for this selection. Expand the filters.")
        else:
            st.info("Run python -m src.market locally to load the vehicle workbook.")
        st.markdown(
            "[IBC How Cars Measure Up](https://www.ibc.ca/insurance-basics/auto/how-cars-measure-up)"
        )
    with c:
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


def data_view(i, x, t):
    a = read("audit.json")
    if i == 2:
        cards(
            ("Policy-years", f"{a['rows']:,}", "47 source fields"),
            ("Policies", f"{a['policies']:,}", "Spanish auto · 2022–24"),
            ("Duplicate rows", str(a["duplicates"]), "Unique ID and year"),
        )
        st.write(
            "Publisher SHA-256 verification → calendar-year history → active snapshot → following-year outcomes → frozen scores."
        )
        st.subheader("Policy-year reconciliation")
        table(read("stages.csv"))
        st.caption(
            "Matched counts require a following observation. The last origin has no follow-up. Excluded rows remain in the historical portfolio."
        )
        with st.expander("Source sample and validation checks"):
            table(read("source_sample.csv"))
            st.json(a)
            st.code(Path("sql/diagnostics.sql").read_text(), language="sql")
        st.caption(
            "All source totals reconcile to history within 0.01. The premium difference sums absolute coverage discrepancies. Zero exposure and nonpositive premium are excluded from snapshots. A missing following year remains censored."
        )
        st.code(Path("sql/cohort.sql").read_text(), language="sql")
        table(x.head(8))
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
        )
        chart(
            px.bar(s, x="year", y=k, color="policy_type", barmode="group").update_xaxes(
                dtick=1
            )
        )
        table(s)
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
        st.write(
            "At the close of year t, transform current policy history. Predict status and losses during t + 1. No future claim, exposure, premium, status or ID enters the feature matrix."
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
        )
        chart(px.histogram(x, x=k, color="cover", nbins=45))
        table(
            x[["premium", "exposure", "annual", "claims", "losses", "cover"]].head(10)
        )
        st.caption(
            "Annual proxy = total premium ÷ exposure. Short periods can distort this proxy. Age refers to vehicle age. Driver age and geography are excluded."
        )
        st.markdown(Path("docs/Data_Dictionary.md").read_text(encoding="utf8"))


def models(i):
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
            "Annual cost = reported claims per exposed year × incurred euros per reported claim. Gamma fits positive policy averages weighted by count. A training count share adjusts for zero-cost rows."
        )
    m = read("metrics.csv")
    subset = m[m.task == task]
    split = st.selectbox("Evaluation", ["holdout", "validation", "train"])
    table(subset[subset.split == split].dropna(axis=1, how="all"))
    st.caption(
        "Ratio = predicted / actual. GLM denotes logistic, Poisson, Gamma or direct Tweedie by target. Lower deviance or Brier is better. Timings are batch milliseconds."
    )
    h = read("holdout.parquet")
    st.subheader("2024 holdout calibration")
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
            s.reset_index(),
            x="Decile",
            y=["pred", "obs"],
            markers=True,
            labels={"value": task.title()},
        )
    )
    if i == 6:
        s["Captured cancellations"] = ((1 - s.obs) * s.weight).cumsum() / (
            (1 - s.obs) * s.weight
        ).sum()
        s["Lift"] = s["Captured cancellations"] / (s.index / 10)
        table(s.reset_index())
        st.write(
            "Logistic regression had slightly better validation AUC and Brier than boosting. Its weaker holdout ranking warrants recalibration checks before a pilot."
        )
    else:
        st.write(
            "The two-part GLM had the lowest validation cost deviance. Boosted frequency was close. Separate models make claim count and size errors visible."
        )
        diag = read("diagnostics.json")
        cards(
            ("Dispersion", f"{diag['dispersion']:.2f}", "Count variance diagnostic"),
            ("Top 1% loss share", f"{diag['tail_share']:.1%}", "Full holdout"),
            ("Cap impact", eur(diag["cap_impact"]), "Full holdout"),
        )
        with st.expander("All diagnostics"):
            st.json(diag)
        st.caption(
            "Tail share measures the top 1% of policy rows. Cap impact is euros removed at €25,000 per row. No cap is applied. Excess zeros and dispersion above one limit Poisson uncertainty estimates."
        )
    st.caption(
        "2022 snapshots split by ID 80/20 for development. Final test uses 2023 snapshots and 2024 outcomes. 40,379 test IDs also appear in training. This tests recurring business."
    )


from src.monitor import alerts


def decision(i, x, d, path, res, z, t, pages):
    r = res.iloc[-1]
    if i in (0, 10):
        cards(
            ("Eligible policies", f"{len(x):,}", "2024 active sample"),
            ("Loss ratio", f"{x.cost.sum()/x.annual.sum():.1%}", "Annual estimate"),
            ("Persistence", f"{x.prob.mean():.1%}", "Renewal proxy"),
            ("Net gain", eur(r.Profit), "Outreach scenario"),
        )
        render_insight(
            f"Pilot {len(z):,} optional calls for {eur(r.Spend)}. At {t.uplift:+.2%} assumed uplift, expect {r.Renewals:.1f} additional renewals. Churn-first targeting yields {eur(res.Profit.iloc[1])}."
            if len(z)
            else "Hold the outreach budget. No calls meet the current constraints and positive-value rule."
        )
        if len(z) and abs(r.Profit - res.Profit.iloc[2]) < 0.01:
            st.caption(
                "Value ranking ties profit ranking under the selected response assumptions."
            )
        st.caption(
            "Scenario only · No measured treatment effect. All policies keep normal service. Adjust the scenario in the sidebar."
        )
    if i == 0:
        with st.container(horizontal=True):
            for j, name in [
                (3, "Portfolio"),
                (5, "Models"),
                (9, "Stress test"),
                (10, "Optimize budget"),
                (11, "Policy detail"),
            ]:
                st.page_link(pages[j], label=name, icon=":material/arrow_outward:")
        a, b = st.columns(2)
        with a:
            st.subheader("Value at risk")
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
        adverse = s.loc[s.Scenario == "Adverse", "Cumulative PV"].item()
        st.write(
            f"Over {t.horizon} years the selected portfolio is worth {eur(x.ltv.sum())} before outreach. The adverse path yields {eur(adverse)}. Matching assumptions produce overlapping lines."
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
        cards(
            ("Conditional", eur(x.conditional.mean()), "Mean if renewed"),
            ("Before renewal", eur(x.ltv.mean()), "Mean discounted value"),
            ("Negative value", f"{(x.ltv<0).mean():.1%}", "At selected horizon"),
        )
        chart(
            px.histogram(
                x,
                x="ltv",
                color="cover",
                nbins=65,
                labels={"ltv": "Expected value (€)"},
            )
        )
        table(path)
        st.caption(
            "Premium, cost, margin and conditional PV are per policy. Expected and cumulative PV are portfolio totals. First-year conditional survival is one."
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
        st.latex(
            r"V=p_0\sum_{j=0}^{H-1}\frac{p_{future}^{j}[P(1+g)^j(1-e-c)-L(1+r)^j]}{(1+d)^{j+1}}"
        )
        st.write(
            "The projection holds future persistence constant after the selected shift. It excludes acquisition costs already spent. Five-year outcomes are unobserved."
        )
    if i == 10:
        compare(res)
        table(res)
        st.caption(
            "ROI and loss ratio are fractions. CPA is cost per incremental renewal. NextROI is unavailable at the capacity limit. Other strategies spend up to the limit even for negative returns."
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
            chart(
                px.line(y, x=axis, y="Profit").add_vline(
                    x=t.budget if axis == "Spend" else t.capacity, line_dash="dot"
                )
            )
            chart(
                px.line(y, x=axis, y="Marginal", labels={"Marginal": "Next call ROI"})
            )
        st.subheader("Break-even uplift")
        vals = np.array([50, 100, 200, 400, 800])
        fees = np.unique([4, 8, 12, 16, t.fee])
        chart(
            px.imshow(
                fees[:, None] / vals,
                x=[str(i) for i in vals],
                y=[str(i) for i in fees],
                labels={"x": "Conditional value (€)", "y": "Fee (€)"},
                text_auto=".1%",
                aspect="auto",
                color_continuous_scale=[THEME["soft_light"], THEME["accent"]],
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
            "Highest gain": best(x.gain),
            "High premium with weak margin": best(x.annual - x.margin * 2),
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
                [
                    "age",
                    "vehicle",
                    "fuel",
                    "tenure",
                    "earlier_claims",
                    "claims",
                    "losses",
                    "annual",
                    "margin",
                    "ltv",
                ],
            ]
        )
        st.caption(
            "Age is vehicle age. Tenure counts observed years. Earlier claims cover one prior calendar year when available. A positive gain may still fall outside capacity."
        )
        table(value(d.loc[[row.name]], t)[1])
        local(row.name, st.selectbox("Explain", ["renewal", "frequency", "severity"]))


def operations(i, x, t):
    if i == 12:
        st.warning(
            "Synthetic randomized experiment · Separate from the assumed response used for budgeting."
        )
        trial = read("trial.csv")
        table(trial)
        st.write(
            "A 1.22 percentage point persistence lift coincided with a negative mean net return in this simulated holdout. Predicting who leaves does not identify who responds."
        )
        curves = read("curves.csv")
        with st.expander("Compare cumulative uplift"):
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
            "Holdout result", ["Renewals", "Qini", "Net value"], horizontal=True
        )
        chart(px.line(curves, x="Contacts", y=k, color="Method"))
        st.caption(
            "40,000 simulated draws. Fit on 24,000, evaluate on 16,000. Inverse assignment weighting estimates incremental outcomes. Qini subtracts the straight-line random expectation. Intervals are approximate 95% renewal intervals."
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
        st.json(read("run.json"))
        h = read("holdout.parquet")
        ref = value(h.sample(len(x), random_state=42), t)[0]
        st.write(
            "Immediate checks · equal-sized samples from 2023 and 2024 active snapshots"
        )
        table(alerts(ref, x))
        k = st.selectbox("Distribution", ["annual", "prob", "cost", "ltv"])
        chart(
            px.histogram(
                pd.concat([ref, x]), x=k, color="year", barmode="overlay", opacity=0.65
            )
        )
        st.subheader("Delayed checks · 2024 outcomes")
        cards(
            ("Brier", f"{((h.prob-h.actual)**2).mean():.4f}", "Status"),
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
        table(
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
        st.write(
            "Investigate feed errors, exposure mix and reserve maturity before retraining. Pause optional calls if financial calibration deteriorates. Real spend, incremental renewals and ROI require a randomized control ledger."
        )
    if i == 14:
        render_contact_card(Path("Cody.JPG"))
        st.write(
            "Independent Spanish portfolio study. For analyst review and voluntary service pilots only. Never use for pricing, non-renewal, denial or limits on routine service."
        )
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
    if i == 0:
        st.markdown(
            """<section class="hero"><p class="eyebrow">Independent case study · Personal auto</p><h1>Auto Insurance Customer Profitability &amp; Renewal Optimization</h1><p class="hero-copy">Integrating Loss Cost, Customer Lifetime Value, Market Risk and Retention Investment Optimization</p></section>""",
            unsafe_allow_html=True,
        )
        st.write(
            "Which policies justify a renewal call? We combine Spanish claims and persistence estimates with Canadian market scenarios to allocate a limited monthly budget."
        )
    else:
        st.title(title)
    d = read("demo.parquet").head(n)
    x, path = value(d, t)
    res, z = optimize(x, t)
    if i in [0, 8, 9, 10, 11]:
        st.caption(
            f"{t.horizon} years · {t.trend:.2%} loss trend · {t.growth:.2%} premium growth · {eur(t.budget)} budget · {t.uplift:.2%} assumed uplift · Spanish policy values in EUR"
        )
        decision(i, x, d, path, res, z, t, pages)
    elif i == 1:
        market()
    elif i <= 4:
        data_view(i, x, t)
    elif i <= 6:
        models(i)
    elif i == 7:
        task = st.selectbox("Linear model", ["renewal", "frequency", "severity"])
        shap = read(task + ".parquet").head(n).drop(columns="base")
        importance = shap.abs().mean().sort_values()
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
            "missingindicator_vehicle": "vehicle",
        }.get(key, key)
        var = var if var in d else "vehicle"
        chart(
            px.scatter(
                d.assign(SHAP=shap[key]).head(1200), x=var, y="SHAP", color="cover"
            )
        )
        local(0, task)
        table(read(task + ".csv"))
        st.caption(
            "Example is the first eligible policy. Exponentiate coefficients for multiplicative changes in odds or mean. Standardized inputs change by one training standard deviation. These associations do not establish causes."
        )
    else:
        operations(i, x, t)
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
