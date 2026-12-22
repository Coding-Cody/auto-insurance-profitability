"""Early policy value study, served from small reproducible evaluation tables."""

from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
from src.clv_validation import PROFILES
from src.presentation import table
from utils.ui import render_insight

STUDIES = {
    "Annual": "Spanish · One year",
    "Two years": "Spanish · Two years",
    "Monthly": "Simulated · 60 months",
}
CONTROLS = ["XGBoost truncated", "XGBoost complete"]
MONEY = {
    k: "€{:,.2f}"
    for k in [
        "Known",
        "Remaining",
        "Forecast",
        "Observed",
        "Gap",
        "MAE",
        "RMSE",
        "Matched MAE",
    ]
}


def leaderboard(data, goal):
    val = data[data.Split == "Validation"].set_index("Model")[goal]
    test = data[data.Split == "Test"].set_index("Model")[goal]
    out = pd.DataFrame({"Validation": val, "Test": test})
    out["Role"] = "Candidate"
    out.loc[out.index.isin(CONTROLS), "Role"] = "Diagnostic"
    winner = val.drop(CONTROLS, errors="ignore").idxmax()
    out.loc[winner, "Role"] = "Selected"
    return winner, out.sort_values("Validation", ascending=False).reset_index()


def censoring(read, k, monthly):
    if monthly:
        r = read("ltv_censoring.csv").query("Window == @k").iloc[0]
        st.write(
            f"Follow-up ends early for **{r.Censored:,.0f} of {r.Eligible:,.0f}** active training policies. The simulator retains the complete ledger for auditing. Each estimate below is average remaining contribution per policy."
        )
        table(
            pd.DataFrame(
                {
                    "Training estimate": [
                        "Treat missing months as zero",
                        "Keep complete records only",
                        "Weight observed months (IPCW)",
                        "Hidden truth · audit only",
                    ],
                    "Remaining": [r.Truncated, r.Complete, r.IPCW, r.Truth],
                    "Gap": [
                        r.Truncated - r.Truth,
                        r.Complete - r.Truth,
                        r.IPCW - r.Truth,
                        0,
                    ],
                }
            ),
            MONEY,
        )
        st.write(
            "Complete records include early cancellations, so filtering for completeness can overrepresent short lifetimes. Inverse probability of censoring weighting (IPCW) gives more weight to months that fewer comparable policies can still provide."
        )
        st.markdown("**Observation support at month 60**")
        table(
            read("ltv_support.csv")
            .query("Window == @k")
            .drop(columns="Window")
            .rename(
                columns={"MaxWeight": "Largest weight", "Effective": "Effective count"}
            ),
            {
                "Support": "{:.1%}",
                "Largest weight": "{:.2f}×",
                "Effective count": "{:,.0f}",
            },
        )
        st.caption(
            "The simulation assigns observation end dates independently of future cash flows within channel. If customers disappear for unmeasured reasons related to losses, this correction can still be biased."
        )
    else:
        st.write(
            "A cancellation ends future contribution. An active policy at the data cutoff has an unknown future. The life table pools eligible year-end snapshots from 2022–24 and removes unknown outcomes from each annual risk set."
        )
        table(
            read("ltv_followup.csv")
            .query("Window == @k")
            .drop(columns="Window")
            .rename(
                columns={
                    "Year": "Year ahead",
                    "Starting": "At risk",
                    "Observed": "Known status",
                }
            )
        )
        render_insight(
            "No third-year outcomes remain. Weighting cannot recover years three to five from these records. Switch to Simulated · 60 months to see a controlled test where every channel has some complete follow-up."
        )
        st.caption(
            "Descriptive survival assumes comparable observed and censored snapshots. The same policy may enter in multiple years in the all-history view. The model tests use mature outcomes only."
        )


def examples(read, model, k):
    t = read("ltv_lifetime.csv").query("Model == @model")
    r = t[t.Window == k].iloc[0]
    st.write(
        f"**{model} · month {k}**. Average contribution earned so far is €{r.Known:,.2f}. Adding €{r.Remaining:,.2f} of expected future contribution gives **€{r.Forecast:,.2f}** through month 60. The test ledger averages €{r.Observed:,.2f}. All amounts are discounted to inception."
    )
    table(
        t[
            [
                "Window",
                "Policies",
                "Known",
                "Remaining",
                "Forecast",
                "Observed",
                "MAE",
                "MatchedMAE",
            ]
        ].rename(columns={"Window": "Month", "MatchedMAE": "Matched MAE"}),
        MONEY,
    )
    st.caption(
        f"Later snapshots exclude policies that already exited. Matched MAE compares the same {r.Matched:,} six-month survivors at all three dates. This retrospective subset never determines training eligibility at earlier dates."
    )
    d = read("ltv_examples.csv").query("Model == @model")
    key = st.selectbox("Simulated test policy", d.ID.unique().tolist())
    example = d[d.ID == key]
    st.write(
        f"**{example.Channel.iloc[0]}** · The model sees only information through each row’s month. Actual 60-month contribution was **€{example.Observed.iloc[0]:,.2f}**."
    )
    table(
        example[
            [
                "Window",
                "Claims",
                "Contacts",
                "Known",
                "Remaining",
                "Forecast",
                "Survival",
            ]
        ].rename(columns={"Window": "Month", "Survival": "Active at 60"}),
        {**MONEY, "Active at 60": "{:.1%}"},
    )
    st.caption(
        "The first 40 test policies active through month six are available for inspection. A large claim can make an individual outcome very different from its expected value."
    )


def early_page(technical, read, cards, chart):
    st.write(
        "**How much can the first few months tell about future profit?** Compare direct predictions of discounted contribution with a benchmark, then check what happens when follow-up ends early."
    )
    study = st.radio(
        "Evidence", list(STUDIES), format_func=STUDIES.get, horizontal=True
    )
    monthly = study == "Monthly"
    annual = study == "Annual"
    a, b = st.columns(2)
    k = a.selectbox(
        "History at prediction",
        [1, 3, 6] if monthly else [1, 3, 6, 0],
        index=1,
        format_func=lambda n: (
            (
                "Month " + str(n)
                if monthly
                else f"Up to {n} month" + ("s" if n > 1 else "") + " of exposure"
            )
            if n
            else "All active policies"
        ),
    )
    goal = b.selectbox("Decision", list(PROFILES))
    if monthly:
        st.write(
            f"**Simulation only.** Policies active at month {k} contribute their price, vehicle value, channel, claims, losses and contacts through that month. Each model predicts remaining profit through month 60. Adding earned profit gives five-year LTV."
        )
    else:
        st.write(
            (
                "**Later-year test.** The 2022 snapshot predicts 2023 for training and validation. The 2023 snapshot predicts 2024 for testing. Only policies active at the end of the outcome year contribute to this continuation proxy."
                if annual
                else "**Within 2022.** Three disjoint policy groups from the same snapshot support training, validation and testing. The target includes both 2023 and 2024 contributions, including partial years before cancellation."
            )
            + (
                " First-observed new business is filtered by insured exposure. Exact customer age is unavailable."
                if k
                else " This view includes renewals."
            )
        )
    st.caption(
        "Fixed study · 15% expenses · 8% commission · 5% annual discount · One policy represents one relationship. Sidebar assumptions apply to scenarios only."
    )

    def subset(name):
        d = read("ltv_" + name + ".csv")
        return d[(d.Study == study) & (d.Window == k)]

    data = subset("metrics")
    test = data[data.Split == "Test"].copy()
    winner, board = leaderboard(data, goal)
    score = board[board.Model == winner].iloc[0]
    cards(
        ("Test policies", f"{test.Policies.iloc[0]:,}", "Active at prediction"),
        ("Validation choice", winner, f"{score.Validation:.2f} points"),
        ("Test score", f"{score.Test:.2f}", "Benchmark = 50"),
    )
    st.write(
        f"**{winner}** leads eligible models on {int(data.Policies.iloc[0]):,} validation policies for {goal.lower()}. Its test score is {abs(score.Test-50):.2f} points {'below' if score.Test<50 else 'above' if score.Test>50 else 'from'} the benchmark. Test results do not change the selection."
    )
    if monthly:
        xgb = test.set_index("Model")
        st.write(
            f"**XGBoost censoring check.** Weighting observed months changes test WAPE from {xgb.loc['XGBoost truncated','WAPE']:.1%} to {xgb.loc['XGBoost IPCW','WAPE']:.1%}. Open Five-year LTV to inspect a single policy."
        )
    tabs = st.tabs(
        ["Model selection", "Test errors", "Right censoring", "Forecast detail"]
        + (["Five-year LTV"] if monthly else [])
    )
    with tabs[0]:
        st.subheader("Validation choice and held-out performance")
        table(board, {"Validation": "{:.2f}", "Test": "{:.2f}"})
        st.caption(
            "The channel benchmark uses weighted remaining profit and channel survival. Truncated and complete-only XGBoost models diagnose censoring bias and are excluded from selection."
            if monthly
            else "All models train across available history lengths. The history filter changes the evaluation group. Both XGBoost depths predict signed value directly and share a separate survival model."
        )
        st.write(
            "Each error is scored relative to the benchmark on the same policies. Equal performance earns 50 points, half the benchmark error earns 66.7. Value ranking uses the share of incorrectly ordered pairs. The decision weights below combine these scores."
        )
        scope = "Channel" if monthly else "Coverage"
        names = [
            scope + " × cohort WAPE",
            scope + " bias",
            "Value ranking",
            "Survival calibration",
            "Brier" if annual else "Integrated Brier",
            "Individual MAE",
        ]
        table(
            pd.DataFrame(PROFILES, index=names).rename_axis("Measure").reset_index(),
            {p: "{:.0f}%" for p in PROFILES},
        )
        st.caption(
            "These decision weights are illustrative. Scores are relative points, not probabilities. A direct forecast already includes exit risk. Multiplying it by survival again would count that risk twice."
        )
    with tabs[1]:
        st.subheader("Remaining value on the test set")
        table(
            test[["Model", "WAPE", "Bias", "Concordance", "MAE", "RMSE", "Gap"]].rename(
                columns={"Concordance": "Value C"}
            ),
            {**MONEY, "WAPE": "{:.1%}", "Bias": "{:.2%}", "Value C": "{:.3f}"},
        )
        st.caption(
            f"WAPE aggregates absolute errors across {scope.lower()} × {'entry quarter' if monthly else 'exposure month'} cells relative to their absolute observed totals. Bias measures the size of group errors relative to premium. Gap is mean forecast less actual. Larger value concordance (C) indicates better pairwise ranking."
        )
        st.subheader("Survival on the same policies")
        br = "Brier" if annual else "Integrated Brier"
        table(
            test[["Model", "SurvivalRank", "Calibration", "Brier"]].rename(
                columns={
                    "SurvivalRank": "Duration C",
                    "Calibration": "Calibration gap",
                    "Brier": br,
                }
            ),
            {"Duration C": "{:.3f}", "Calibration gap": "{:.2%}", br: "{:.4f}"},
        )
        st.caption(
            "Duration C ranks observed active periods within the horizon. It is reported separately from monetary ranking. Calibration averages absolute group survival gaps. Brier measures squared probability error across all policies and time points."
            + (" All regression models share a monthly exit model." if monthly else "")
        )
        st.subheader("Decision scores on the test set")
        table(test[["Model", *PROFILES]], {p: "{:.2f}" for p in PROFILES})
    with tabs[2]:
        st.subheader("What happens after observation stops?")
        censoring(read, k, monthly)
    with tabs[3]:
        choices = test.Model.tolist()
        model = st.selectbox(
            "Inspect a model",
            choices,
            index=choices.index("XGBoost IPCW" if monthly else "XGBoost depth 2"),
        )
        curves = subset("curves").query("Model == @model")
        row = curves.iloc[0]
        item = test[test.Model == model].iloc[0]
        st.write(
            f"Mean future value was **€{item.Observed:,.2f}** against a forecast of **€{item.Forecast:,.2f}** per policy."
        )
        if model != choices[0]:
            st.write(
                f"Compared with {choices[0].lower()}, the change in MAE was **€{item.MAE-test.MAE.iloc[0]:+,.2f}**. The paired 95% bootstrap interval spans €{row.Low:+,.2f} to €{row.High:+,.2f}. "
                + (
                    "The interval includes zero."
                    if row.Low <= 0 <= row.High
                    else "Negative differences favour the inspected model."
                )
            )
        st.markdown("**Share still active**")
        if monthly:
            fig = px.line(
                curves,
                x="Period",
                y=["Observed", "Forecast"],
                labels={"Period": "Month since inception", "value": "Active share"},
            )
            chart(
                fig.update_yaxes(tickformat=".0%").update_layout(
                    legend=dict(orientation="h", y=1.15)
                )
            )
        else:
            table(
                curves[["Period", "Observed", "Forecast", "Brier"]].rename(
                    columns={"Period": "Year ahead"}
                ),
                {"Observed": "{:.1%}", "Forecast": "{:.1%}", "Brier": "{:.4f}"},
            )
        st.markdown("**Contribution by group**")
        groups = subset("groups").query("Model == @model")
        table(
            groups.rename(
                columns={
                    "Group": scope,
                    "Cohort": "Quarter" if monthly else "Exposure month",
                }
            )[
                [
                    scope,
                    "Quarter" if monthly else "Exposure month",
                    "Policies",
                    "Observed",
                    "Forecast",
                    "Gap",
                ]
            ],
            MONEY,
        )
    if monthly:
        with tabs[4]:
            st.subheader("From early history to total policy value")
            total_model = st.selectbox(
                "Five-year forecast model", choices, index=choices.index("XGBoost IPCW")
            )
            examples(read, total_model, k)
    with st.expander("Study design and limitations"):
        st.markdown(Path("docs/Early_LTV.md").read_text(encoding="utf8"))
    if technical:
        with st.expander("Training and evaluation code"):
            for script in ["monthly" if monthly else "ltv_study", "ltv_metrics"]:
                st.code(
                    Path(f"src/{script}.py").read_text(encoding="utf8"),
                    language="python",
                )
