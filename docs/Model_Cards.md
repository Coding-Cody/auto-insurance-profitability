### Version 1 · Decision support

Training uses 2022 active snapshots with a 2023 label and ID modulo five outside zero. The remaining fifth is validation. One unmatched origin is censored. Test uses all 105,355 matched 2023 snapshots with 2024 status. Rate metrics retain 105,307 positive exposures. These two transitions provide one prospective test. Recurring policies overlap by design. No five-year follow-up exists.

* **Frequency**. Poisson log link with exposure weights, alpha 0.02. Holdout deviance 1.073 versus 1.210 constant. Count calibration 96.36%. Dispersion 1.80 and excess zeros make Poisson variance unreliable. Compare negative binomial with more periods before deriving intervals.
* **Severity**. Gamma log link, alpha 0.15, count-weighted positive row averages. Holdout deviance 1.083 versus 1.109. Positive calibration 99.22%. Multiply by training share 89.28% of reported claims in positive rows. The global share may conceal segment differences. No individual claim size distribution can be recovered.
* **Loss cost**. Product of adjusted severity and frequency. Holdout Tweedie deviance 88.046 versus 88.227 direct GLM and 93.574 constant. Predicted €291.50 versus €302.15 observed per exposed year. The constant is closer on the overall mean. Keep an aggregate reserve review. Rank and calibration serve different purposes.
* **Persistence**. Logistic C 0.1. AUC 0.684 validation and 0.626 holdout, Brier 0.1468 versus 0.1531 constant. Mean forecast 1.81% above actual on a relative basis. Verify reliability before treating estimates as budget inputs. Investigate a later calibration window.

Regularization and modest 80-tree challenger settings were fixed for comparability. No exhaustive tuning. Selection balances validation deviance, Brier, stable interpretation and maintenance. The product overpredicts validation losses by 11.78% and underpredicts holdout losses by 3.53%. Watch temporal instability.

For analysts only. Review coverage, premium and payment subgroup errors, access to service and proxy discrimination. Excluding sensitive fields cannot establish fairness. Require actuarial, privacy and business approval, documented purpose, limited retention, access controls and human review. Stop outreach on integrity incidents. Preserve previous model, schema, transformed snapshot and approvals for rollback. No regulatory compliance or transferability claim.


### Retrospective challenger study

The score used for valuation retains Poisson and Gamma GLMs plus logistic regression. The expanded comparison fits XGBoost and LightGBM with matching Poisson, Gamma, Tweedie and binary targets. Both hybrid challengers change only the frequency estimate while keeping the adjusted Gamma GLM severity fixed. XGBoost improves validation frequency deviance from 1.0580 to 1.0531. Its hybrid cost deviance changes from 84.3038 on validation to 88.1464 on later outcomes, compared with 84.6019 and 88.0457 for the two GLMs. The 2024 data were already available when extending the candidate set. Require new temporal evidence before replacing the original forecast.

Direct LTV regression is a separate experiment with a signed profit target. See [Early LTV](Early_LTV.md). Customer-month scale and high-cardinality broker examples in Model Selection illustrate future benchmark designs. No CatBoost or large-scale runtime results are claimed.
