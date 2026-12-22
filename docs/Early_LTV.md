### What value is being predicted?

The unit is a policy. Customer identities across contracts are unavailable. Direct regression estimates expected discounted contribution with exits already reflected in the outcome. Negative contributions remain in the target. A call decision needs a separate estimate of value conditional on renewal and an estimate of incremental retention. The existing optimizer therefore keeps the component forecasts.

### What can the Spanish records establish?

- **One year.** Split 2022 snapshots by policy ID into 50,459 training and 12,648 validation records. Evaluate on 105,355 snapshots from 2023 with 2024 outcomes. Returning policies can appear across calendar years. The continuation proxy sets contribution to zero if inactive by the next year-end. Coverage averages of loss cost and persistence with each policy's annualized premium form the reference.
- **Two years.** Only 2022 has two subsequent years. A seeded policy split yields 37,863 training, 12,622 validation and 12,622 test policies. Count both years of earned contribution including the year of exit. The reference predicts average two-year value by coverage. A separate challenger estimates each year's contribution conditional on entering it and weights the second by persistence. This checks a longer target within one vintage. It cannot establish stability across vintages.
- **Early history.** Require new business at first observation, active at year-end, with at most the chosen months of exposure. Annual records do not identify the exact inception date or the historical reporting delay of claims. A live rollout needs dated as-of snapshots. Coverage substitutes for unavailable sales channel. The cohort groups exposure rounded up to months.
- **Direct models.** Ridge and two [XGBoost](https://xgboost.readthedocs.io/en/stable/parameter.html) regressors use the same snapshot inputs. Boosting uses squared error, 90 rounds, learning rate 0.05 and depth 2 or 4. Separate logistic or boosted classifiers estimate conditional persistence among policies still exposed. Both boosted regressions use the same depth-2 survival model. Selection compares a fixed candidate set for each decision and window.

### Why simulate follow-up?

The simulation generates 36,000 policies with monthly premiums, claims, service contacts and elevated exit risk at annual renewal. Each landmark has a separate fit. Eligibility requires survival through that month only. The first 22,000 policies supply training data, the next 6,000 validation and the last 8,000 testing, before eligibility filtering. The outcome ends at cancellation or month 60. Any value after five years lies outside the study.

For training, an assigned observation cutoff between months 7 and 59 affects 30% of broker, 50% of direct and 70% of partner policies in expectation. Others have observation windows through month 60. A known cancellation makes later contributions zero. A cutoff while active leaves future payments unknown.

**Partitioned IPCW.** For each channel and future month, estimate the fraction of training observation windows reaching that month, including assigned windows for early exits. Divide observed monthly amounts by that fraction and sum by policy. Fit Ridge and depth-3 XGBoost to the adjusted targets. Compare identical tree settings with missing months set to zero and with incomplete records removed. A separate discrete-time logistic model estimates monthly exit hazards from observed months at risk. The channel reference uses weighted means and product-limit survival.

This design assumes conditional independence of observation and future outcomes, with positive observation probability at every required month. The build rejects zero support. Known administrative windows make this estimator possible here. With unknown dropout dates, estimate censoring hazards from risk sets and check weight stability. With no mature cohorts, shorten the target or state explicit extrapolation assumptions. See [Cost Analysis with Censored Data](https://pmc.ncbi.nlm.nih.gov/articles/PMC2748913/).

### How should the scores be read?

Validation and test ledgers are complete for the evaluated horizon. Monetary errors concern remaining contribution. Signed gaps retain direction. Bias is the premium-weighted root mean square of group gaps relative to discounted premium. WAPE can become unstable when group profits approach zero. Concordance excludes pairs tied on actual value and gives half credit for tied predictions. Duration concordance uses restricted active periods on complete outcomes.

Survival calibration averages absolute group-by-cohort differences weighted by policy count, then averages over time. Integrated Brier here is the equally spaced discrete average of squared survival errors through the horizon. One time point gives ordinary Brier. Censored evaluation would require [survival metrics accounting for censoring](https://scikit-survival.readthedocs.io/en/stable/user_guide/evaluating-survival-models.html).

Each component receives the benchmark's share of combined model and benchmark error on a 100-point scale. Two zero errors receive 50. Ranking uses one minus monetary concordance. The 95% interval uses 400 paired policy resamples with fixed predictions. It covers the MAE difference alone and omits refitting and model-selection uncertainty.
