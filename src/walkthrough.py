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
        f"Premium less claims per exposed year went from €{before.Premium-before.Loss:,.0f} in 2022 to €{after.Premium-after.Loss:,.0f} in 2024, before expenses. The same premium can support very different contributions when expected claims vary."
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
        "Frequency multiplied by severity gives expected annual loss cost. Subtract expected claims, expenses and commissions from annual premium to estimate annual underwriting contribution. Persistence determines how much of that contribution is likely to materialize."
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
        "**Which models drive policy value?** The current forecast uses three generalized linear models (GLMs). Poisson and Gamma describe the outcomes being modelled. Both linear models and boosted trees can use these objectives."
    )
    m = read("metrics.csv")
    choices = [
        ("frequency", "Frequency", "GLM", "Poisson GLM"),
        ("severity", "Severity", "GLM", "Gamma GLM"),
        (
            "cost",
            "Annual loss cost",
            "Frequency × severity",
            "Poisson GLM × adjusted Gamma GLM",
        ),
        ("renewal", "Persistence", "GLM", "Logistic regression"),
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
            columns=["Target", "Model in use", "Measure", "Validation", "2024 test"],
        ),
        {"Validation": "{:.4f}", "2024 test": "{:.4f}"},
    )
    st.caption(
        "Lower is better within each row. Training and validation use separate policies with 2023 outcomes. The next year checks stability over time. Some policies return in 2024."
    )
    st.subheader("Which algorithm would fit the data?")
    current, scale, categories = st.tabs(
        ["Policy records", "Customer-month data", "Many categories"]
    )
    with current:
        n = int(number("frequency", "GLM", "train", "n"))
        n_sev = int(number("severity", "GLM", "train", "n"))
        st.write(
            f"**Test XGBoost alongside GLMs and LightGBM.** The source contains 354,140 policy-year records. After the time split and eligibility checks, frequency has {n:,} training rows and severity has only {n_sev:,}. The smaller sample makes it important to check whether extra complexity helps."
        )
        st.write(
            "A shallow tree can detect interactions such as prior claims having different implications across vehicle ages. Compare all three approaches on identical inputs, weights and dates, then check whether better claim forecasts also improve total loss cost."
        )
    with scale:
        st.write(
            "**At tens of millions of customer-months, benchmark LightGBM early.** Histogram-based training makes it a candidate when compute and memory constrain the number of experiments. Compare it with histogram-based XGBoost under the same hardware and tuning budget."
        )
        st.write(
            "Keep each customer's future months out of training when scoring an earlier snapshot. Use rolling time splits, track peak memory and training time, then compare survival calibration, value error and scoring latency. Repeated months can add many rows without adding many independent customers."
        )
        st.caption(
            "Scale scenario only. LightGBM was fitted on the annual data. This study did not run a multi-million-row speed test."
        )
    with categories:
        st.write(
            "**Test CatBoost when broker ID, product and region have many distinct values.** Compare native categorical handling with a regularized baseline. Rare brokers may have very little history, so report errors separately for established, rare and unseen brokers."
        )
        st.write(
            "Build features as of each prediction date. Keep later losses out of historical category statistics. Add a broker holdout if the rollout includes new distributors, then compare channel bias and channel × cohort WAPE."
        )
        st.caption(
            "Proposed experiment. The Spanish model uses coverage, payment frequency, bonus score and fuel type as categorical inputs. Broker IDs are unavailable. CatBoost has no measured result here."
        )
    st.subheader("Which model wins on validation?")
    target = st.radio(
        "Compare alternatives",
        ["Annual loss cost", "Persistence", "Frequency", "Severity"],
        horizontal=True,
    )
    task, _, model, name = next(c for c in choices if c[1] == target)
    metric = "Brier" if task == "renewal" else "deviance"
    candidates = m[(m.task == task) & (m.split == "validation")].sort_values(metric)
    family = {
        "frequency": "Poisson",
        "severity": "Gamma",
        "cost": "Tweedie",
        "renewal": "binary",
    }[task]
    display_name = {
        "GLM": "Tweedie GLM" if task == "cost" else name,
        "Mean": "Portfolio mean",
        "Frequency × severity": "Poisson GLM × Gamma",
        "LightGBM": f"LightGBM · {family}",
        "XGBoost": f"XGBoost · {family}",
    }
    definition = {
        "frequency": "Forecast claims per insured year. Divide the claim count by exposure and weight by exposure so a short policy contributes less than a full year. The Poisson GLM uses a log link. The two tree models can learn nonlinear effects.",
        "severity": "Forecast average cost per reported claim on policy-years with positive losses. Weight by claim count. The Gamma GLM uses a log link and predicts positive values. A separate training share adjusts for claims on zero-cost rows when converting to annual cost.",
        "cost": "Compare direct loss per exposed year with a two-part forecast. Direct Tweedie models allow zero losses and positive amounts. In each two-part row the frequency model changes while the same adjusted Gamma GLM supplies claim size.",
        "renewal": "Predict whether a policy will be active at the next year-end. Each policy has equal weight. Brier score checks probability accuracy, while AUC asks whether continuing policies rank above cancellations.",
    }
    st.write(definition[task])
    leader = candidates.iloc[0]
    active = number(task, model, "validation", metric)
    gain = (active - leader[metric]) / active
    if leader.model == model:
        st.markdown(
            f"**{display_name[model]}** has the lowest validation error and supplies the current forecast."
        )
    else:
        st.markdown(
            f"**{display_name.get(leader.model, leader.model)}** reduces validation error by **{gain:.2%}** relative to the model in use. The current forecast retains the original GLMs for interpretable policy-level effects."
        )
    comparison = []
    for _, r in candidates.iterrows():
        comparison.append(
            [
                display_name.get(r.model, r.model),
                (
                    "In use"
                    if r.model == model
                    else "Lowest error" if r.model == leader.model else "Alternative"
                ),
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
            "Validation error": "{:.4f}",
            "Test error": "{:.4f}",
            secondary: "{:.3f}" if task == "renewal" else "{:.1%}",
        },
    )
    st.caption(
        "Brier score measures probability error. AUC measures ranking, with higher values indicating better discrimination."
        if task == "renewal"
        else "Forecast / actual measures aggregate calibration on validation data. A value of 100% means the totals match, even if individual predictions differ."
    )
    rationale = {
        "cost": "The XGBoost frequency and Gamma severity combination leads on validation. Its advantage disappears in 2024. Direct LightGBM comes closest to the validation total among fitted regressions. A budget forecast therefore needs a separate calibration check.",
        "frequency": "XGBoost has the lowest validation deviance. To see how much that matters for pricing, switch to Annual loss cost and compare the three frequency models paired with the same claim size estimates.",
        "severity": "The Gamma GLM leads on validation deviance, while LightGBM has lower absolute error. A few very large losses can move the portfolio mean. Check both fit and aggregate calibration before setting a budget.",
        "renewal": "Logistic regression had a small advantage in both validation Brier score and AUC. Its AUC fell from 0.684 to 0.626 in 2024. That weakens the case for using persistence alone to prioritize calls.",
    }
    render_insight(rationale[task])
    st.caption(
        "The XGBoost and hybrid comparisons extend an earlier study after its 2024 outcomes were known. These are retrospective checks. A fresh cohort is needed before promoting a challenger."
    )
    with st.expander("Check sample size and training fit"):
        details = []
        for candidate in candidates.model:
            details.append(
                [
                    display_name.get(candidate, candidate),
                    int(number(task, candidate, "train", "n")),
                    number(task, candidate, "train", metric),
                    int(number(task, candidate, "validation", "n")),
                    int(number(task, candidate, "holdout", "n")),
                ]
            )
        table(
            pd.DataFrame(
                details,
                columns=[
                    "Candidate",
                    "Train rows",
                    "Train error",
                    "Validation rows",
                    "Test rows",
                ],
            ),
            {"Train error": "{:.4f}"},
        )
        st.caption(
            "Training error describes in-sample fit. Each split counts records with positive evaluation weight. Compare models on the same outcome and split."
        )
    if technical:
        with st.expander("Estimator settings and candidate design"):
            st.write(
                "The scikit-learn estimators are PoissonRegressor (alpha 0.02), GammaRegressor (alpha 0.15), TweedieRegressor (power 1.5, alpha 0.2) and LogisticRegression (C 0.1). The direct Tweedie GLM is a challenger."
            )
            st.write(
                "All three families share training-only imputation, scaling and one-hot encoding. Both tree libraries use 80 rounds and a learning rate of 0.045. XGBoost uses depth 3 and minimum child weight 30. LightGBM uses 12 leaves and at least 150 observations per leaf. These are fixed configurations with different complexity controls."
            )
            st.markdown(
                "[XGBoost objectives](https://xgboost.readthedocs.io/en/stable/parameter.html) · [LightGBM histogram training](https://lightgbm.readthedocs.io/en/stable/Features.html) · [CatBoost categorical features](https://catboost.ai/docs/en/features/categorical-features)"
            )
    r = example(x)
    st.subheader(f"Policy {int(r.id)} · Model outputs")
    st.write(
        f"The selected models predict {r.frequency:.3f} claims per year at €{r.severity:,.2f} per claim, giving €{r.cost:,.2f} in annual loss cost. The probability of remaining active is {r.prob:.1%}. These estimates feed the next step."
    )
    st.subheader("Could a single model predict value directly?")
    st.write(
        "Ridge regression and XGBoost can learn discounted contribution from a short policy history. The early LTV study compares them with simpler forecasts. The component approach also gives a separate estimate of the contribution at stake if a policy renews, which the outreach decision requires."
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
    st.subheader(f"Policy {int(r.id)} · From annual contribution to lifetime value")
    st.write(
        f"**1. Estimate the annual contribution.** The annual premium of €{r.annual:,.2f} covers expected claims of €{r.cost:,.2f} and expenses and commissions of €{r.annual*(t.expense+t.commission):,.2f}. That leaves {format_cell('contribution',r.contribution,'€{:,.2f}')} of expected first-year contribution."
    )
    st.write(
        f"**2. Value the policy if it renews.** A renewal gives the first year a 100% survival weight. Each additional year multiplies the prior weight by the assumed continuation rate of {min(1,max(0,r.prob+t.future_shift)):.1%}. Discounting the expected contributions at {t.discount:.2%} gives a conditional value of {format_cell('conditional',r.conditional,'€{:,.2f}')}."
    )
    table(
        flows[["Year", "Contribution", "Survival", "Conditional PV"]].rename(
            columns={
                "Survival": "Chance still active",
                "Conditional PV": "Discounted contribution",
            }
        ),
        {
            "Contribution": "€{:,.2f}",
            "Chance still active": "{:.1%}",
            "Discounted contribution": "€{:,.2f}",
        },
    )
    render_insight(
        f"3. Account for the current decision. With {r.prob:.1%} persistence, expected value before renewal is {format_cell('ltv',r.ltv,'€{:,.2f}')}. The probability of renewal enters this calculation once."
    )
    st.caption(
        "The example follows one policy in the 2024 sample. The portfolio figures below average individual forecasts, preserving each policy’s own risk and persistence."
    )
    st.subheader("Value across the selected portfolio")
