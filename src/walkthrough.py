"""Presentation layer for the guided policy valuation case."""

import pandas as pd
import streamlit as st
import plotly.express as px
from src.economics import value
from src.presentation import table, format_cell, COVERAGE
from utils.ui import render_insight

EXAMPLE_ID = 126733


def example(d):
    hits = d[d.id == EXAMPLE_ID]
    return (hits if len(hits) else d).iloc[0]


def overview(read, cards, chart, pages, technical, n):
    st.markdown(
        """<section class="hero"><p class="eyebrow">Personal auto insurance · Spain · 2022–2024</p>
    <h1>Which renewals are worth a call?</h1>
    <p class="hero-copy">A renewal brings in premium and creates a new obligation to pay claims. Policy lifetime value helps estimate how much an insurer can justify spending on an extra service call.</p></section>""",
        unsafe_allow_html=True,
    )
    audit = read("audit.json")
    stages = read("stages.csv")
    years = read("portfolio.csv").groupby("year", as_index=False).sum(numeric_only=True)
    last = years.iloc[-1]
    origin = stages.loc[stages.year == 2023].iloc[0]
    cards(
        ("Policy records", f"{audit['rows']:,}", "One row per policy and year"),
        ("Distinct policies", f"{audit['policies']:,}", "Across three years"),
        (
            "2024 loss ratio",
            f"{last.total_incurred/last.total_premium:.1%}",
            "Incurred loss / premium",
        ),
        (
            "Still active",
            f"{origin.continued/origin.matched:.1%}",
            "2023 policies followed into 2024",
        ),
    )
    st.write(
        "The source is an [anonymized Spanish motor portfolio](https://doi.org/10.17632/sw4jmdb2sm.1). Each ID follows one policy. A customer may hold several policies, so the analysis estimates value at the policy level."
    )
    st.subheader("How much premium remains after claims?")
    annual = years.assign(
        Premium=years.total_premium / years.total_exposure,
        Loss=years.total_incurred / years.total_exposure,
    )
    annual["Year"] = annual.year.astype(str)
    f = px.bar(
        annual,
        x="Year",
        y=["Premium", "Loss"],
        barmode="group",
        text_auto=".0f",
        labels={"value": "Euros per exposed year"},
    )
    chart(f.update_yaxes(tickprefix="€"), 310)
    before, after = annual.iloc[0], annual.iloc[-1]
    render_insight(
        f"Premium less claims per exposed year went from €{before.Premium-before.Loss:,.0f} in 2022 to €{after.Premium-after.Loss:,.0f} in 2024, before expenses. The same premium can support very different margins when expected claims vary."
    )
    st.caption(
        "One exposed year represents twelve months of insurance. The source reports total premium, used here as an earned-premium proxy. Changes in the mix of policies also affect the averages."
    )
    st.subheader("From a historical portfolio to a renewal decision")
    st.write(
        f"The final historical test uses {int(origin.matched):,} policies with known 2024 outcomes. The outreach example then uses a separate snapshot of {n:,} active policies at the end of 2024. Future renewals, service costs and response to calls are scenario assumptions."
    )
    st.write(
        "The key question is whether expected contribution from an additional renewal can cover the cost of contacting that policyholder. Answering it requires forecasts of claims, persistence and the value of future years."
    )
    if pages:
        with st.container(horizontal=True):
            st.page_link(pages[2], label="Inspect the data checks")
            st.page_link(pages[3], label="Explore portfolio segments")
    if technical:
        with st.expander("Annual source totals"):
            table(
                years[
                    [
                        "year",
                        "rows",
                        "total_exposure",
                        "total_premium",
                        "total_claims",
                        "total_incurred",
                    ]
                ]
            )
            st.code(open("sql/cohort.sql", encoding="utf8").read(), language="sql")


def targets(read, x):
    st.write(
        "The forecast starts with a policy that is active at year-end. Only information available by that date can enter the model. The following year supplies the outcomes for evaluation."
    )
    st.subheader("Three predictions feed the valuation")
    table(
        pd.DataFrame(
            [
                [
                    "Claim frequency",
                    "Reported claims per exposed year",
                    "How often a claim may occur",
                ],
                [
                    "Claim severity",
                    "Incurred loss per reported claim",
                    "How much each claim may cost",
                ],
                [
                    "Persistence",
                    "Active status one year later",
                    "How likely the policy is to continue",
                ],
            ],
            columns=["Target", "Following-year outcome", "Purpose"],
        )
    )
    st.write(
        "Frequency multiplied by severity gives expected annual loss cost. Deducting that cost and expenses from premium gives annual margin. Persistence determines how much of that margin is likely to materialize."
    )
    st.caption(
        "The file has no exact expiry date or cancellation reason. Continued activity is a renewal proxy. Missing follow-up remains unknown."
    )
    st.subheader("How the time split protects the test")
    m = read("metrics.csv")
    counts = m[(m.task == "renewal") & (m.model == "GLM")].set_index("split").n
    table(
        pd.DataFrame(
            [
                ["Fit candidates", "2022", "2023", counts.train],
                ["Compare candidates", "2022", "2023", counts.validation],
                ["Final test", "2023", "2024", counts.holdout],
                ["Illustrate future decisions", "2024", "Unobserved", len(x)],
            ],
            columns=["Use", "Snapshot", "Outcome year", "Policies"],
        )
    )
    st.caption(
        "Policy ID separates training and validation within the first snapshot. The later test includes 40,379 policy IDs also seen in training, matching the recurring nature of renewals. The last row is the selected demonstration sample."
    )
    r = example(x)
    render_insight(
        f"Follow policy {int(r.id)} through the case. Its 2024 record shows {COVERAGE.get(r.cover,r.cover).lower()}, €{r.premium:,.2f} of premium over {r.exposure:.2f} exposed years and {int(r.claims)} reported claims. This produces an annualized premium estimate of €{r.annual:,.2f}."
    )
    st.subheader("Explore the policy inputs")


def selection(read, x, pages, technical):
    st.write(
        "Model selection used the 2023 validation outcomes. The next calendar year tests whether the chosen models still perform on later business. Each prediction answers a different question, so compare errors within a target."
    )
    m = read("metrics.csv")
    choices = [
        ("frequency", "Frequency", "GLM", "Poisson"),
        ("severity", "Severity", "GLM", "Gamma"),
        ("cost", "Annual loss cost", "Frequency × severity", "Frequency × severity"),
        ("renewal", "Persistence", "GLM", "Logistic"),
    ]

    def number(task, model, split, metric):
        return m.loc[
            (m.task == task) & (m.model == model) & (m.split == split), metric
        ].item()

    rows = []
    for task, title, model, name in choices:
        metric = "Brier" if task == "renewal" else "deviance"
        rows.append(
            [
                title,
                name,
                {
                    "frequency": "Poisson deviance",
                    "severity": "Gamma deviance",
                    "cost": "Tweedie deviance",
                    "renewal": "Brier score",
                }[task],
                number(task, model, "validation", metric),
                number(task, model, "holdout", metric),
            ]
        )
    table(
        pd.DataFrame(
            rows,
            columns=["Target", "Selected model", "Measure", "Validation", "Final test"],
        ),
        {"Validation": "{:.3f}", "Final test": "{:.3f}"},
    )
    st.caption(
        "Lower is better within each row. Different measures have different scales. Annual loss cost combines the selected frequency and severity models."
    )
    st.subheader("Why these models?")
    target = st.radio(
        "Compare alternatives",
        ["Annual loss cost", "Persistence", "Frequency", "Severity"],
        horizontal=True,
    )
    task, _, model, name = next(c for c in choices if c[1] == target)
    metric = "Brier" if task == "renewal" else "deviance"
    candidates = m[(m.task == task) & (m.split == "validation")].sort_values(metric)
    display_name = {
        "GLM": {
            "frequency": "Poisson",
            "severity": "Gamma",
            "cost": "Direct Tweedie",
            "renewal": "Logistic",
        }[task],
        "Mean": "Portfolio mean",
    }
    rationale = {
        "cost": "The two-part forecast had the lowest validation deviance, narrowly ahead of direct Tweedie. Separating claim counts from claim sizes also helps the claims team investigate forecast errors. LightGBM came closer to the aggregate validation loss, so total cost still needs a separate check.",
        "frequency": "LightGBM achieved slightly lower validation deviance. The difference was under 0.1%. The Poisson model keeps the exposure adjustment and individual effects easy to explain. The small predictive sacrifice was accepted for that transparency.",
        "severity": "The Gamma model had the lowest validation deviance. LightGBM had lower absolute error. The choice prioritizes relative fit on positive claim averages. A training adjustment accounts for reported claims on zero-cost rows.",
        "renewal": "Logistic regression had a small advantage in both Brier score and ranking during validation. Its AUC fell from 0.684 to 0.626 in the final test. This limits confidence in individual rankings even when the average persistence forecast looks reasonable.",
    }
    render_insight(rationale[task])
    comparison = []
    for _, r in candidates.iterrows():
        comparison.append(
            [
                display_name.get(r.model, r.model),
                "Selected" if r.model == model else "Alternative",
                r[metric],
                r.AUC if task == "renewal" else r.ratio,
                number(task, r.model, "holdout", metric),
            ]
        )
    secondary = "Validation AUC" if task == "renewal" else "Forecast / actual"
    table(
        pd.DataFrame(
            comparison,
            columns=["Candidate", "Role", "Validation error", secondary, "Test error"],
        ),
        {
            "Validation error": "{:.4f}" if task == "renewal" else "{:.3f}",
            "Test error": "{:.4f}" if task == "renewal" else "{:.3f}",
            secondary: "{:.3f}" if task == "renewal" else "{:.1%}",
        },
    )
    st.caption(
        "Brier score measures probability error. AUC measures ranking, with higher values indicating better discrimination."
        if task == "renewal"
        else "Forecast / actual measures aggregate calibration on validation data. A value of 100% means the totals match, even if individual predictions differ."
    )
    r = example(x)
    st.subheader(f"Policy {int(r.id)} · Model outputs")
    st.write(
        f"The selected models predict {r.frequency:.3f} claims per year at €{r.severity:,.2f} per claim, giving €{r.cost:,.2f} in annual loss cost. The probability of remaining active is {r.prob:.1%}. These estimates feed the next step."
    )
    st.subheader("Could a single model predict value directly?")
    st.write(
        "Ridge regression and XGBoost can learn discounted contribution from a short policy history. The early LTV study compares them with simpler forecasts. The component approach also gives a separate estimate of the margin at stake if a policy renews, which the outreach decision requires."
    )
    if pages:
        with st.container(horizontal=True):
            for k in [18, 5, 6, 7]:
                st.page_link(pages[k])
    if technical:
        with st.expander("Training and validation code"):
            st.code(open("src/train.py", encoding="utf8").read(), language="python")


def valuation(d, x, t):
    r = example(x)
    _, flows = value(d.loc[[r.name]], t)
    st.subheader(f"Policy {int(r.id)} · From annual margin to lifetime value")
    st.write(
        f"**1. Estimate the annual margin.** The annual premium of €{r.annual:,.2f} covers expected claims of €{r.cost:,.2f} and expenses and commissions of €{r.annual*(t.expense+t.commission):,.2f}. That leaves {format_cell('margin',r.margin,'€{:,.2f}')} of expected first-year contribution."
    )
    st.write(
        f"**2. Value the policy if it renews.** A renewal gives the first year a 100% survival weight. Each additional year multiplies the prior weight by the assumed continuation rate of {min(1,max(0,r.prob+t.future_shift)):.1%}. Discounting the expected margins at {t.discount:.2%} gives a conditional value of {format_cell('conditional',r.conditional,'€{:,.2f}')}."
    )
    table(
        flows[["Year", "Margin", "Survival", "Conditional PV"]].rename(
            columns={
                "Survival": "Chance still active",
                "Conditional PV": "Discounted margin",
            }
        ),
        {
            "Margin": "€{:,.2f}",
            "Chance still active": "{:.1%}",
            "Discounted margin": "€{:,.2f}",
        },
    )
    render_insight(
        f"3. Account for the current decision. With {r.prob:.1%} persistence, expected value before renewal is {format_cell('ltv',r.ltv,'€{:,.2f}')}. The probability of renewal enters this calculation once."
    )
    st.caption(
        "The example follows one policy in the 2024 sample. The portfolio figures below average individual forecasts, preserving each policy’s own risk and persistence."
    )
    st.subheader("Value across the selected portfolio")
