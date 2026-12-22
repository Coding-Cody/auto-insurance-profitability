### What the data can verify

The test covers the first discounted cash flow of a policy-level CLV proxy. A 2023 origin must be active, have positive premium and exposure, and have observed 2024 status. The 105,355 records include 40,379 training IDs in a later period. Results apply to recurring business. There is no independent five-year test or randomized intervention outcome.

The forecast multiplies expected annual contribution by predicted persistence and discounts one year. The outcome uses reported 2024 premium after the same assumed expense and commission shares, less incurred loss, discounted one year and counted only if active at year-end. Short exposures on cancellations are excluded from this target. The model learned annual loss cost on all positive exposures, so selection into continued coverage can distort this comparison. Full-book cash flows require dated policy events and claims development.

### Six diagnostics

1. **Coverage × cohort WAPE.** For each of ten coverage and first-observed-year cells, compare predicted and observed totals. Divide the sum of absolute gaps by the sum of absolute observed cell totals. This prevents positive and negative contributions from cancelling in the denominator. Errors above 100% are possible. Sales channels are unavailable.
2. **Coverage bias magnitude.** Measure the signed gap as a fraction of each coverage’s discounted reported premium, including partial-year premium. Take the premium-weighted root mean square across coverages. Large systematic misses matter more. Inspect the signed breakdown to see direction.
3. **Value concordance.** Compare every pair with unequal observed contributions. Correct order earns one point and a tied prediction earns half. The calculation converts [Kendall tau-b](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kendalltau.html) to an outcome-pair denominator. This measures monetary ranking, distinct from time-to-event concordance and causal uplift.
4. **Persistence calibration.** Group policies by predicted persistence decile. Weight the absolute difference between average probability and observed active share by group size. Assess both forecasts using those same groups. The result depends on binning.
5. **One-year Brier score.** Average squared probability error for 2024 active status. This measures discrimination as well as calibration. An [integrated Brier score](https://scikit-survival.readthedocs.io/en/stable/api/generated/sksurv.metrics.integrated_brier_score.html) requires multiple evaluation times. Only one independent horizon is available.
6. **Individual MAE.** Average absolute euro error for each policy. Compare it with the median, 90th percentile and RMSE to see how the loss tail affects interpretation.

### How the score works

The benchmark retains each policy’s annualized premium. It uses the historical active rate and exposure-weighted loss cost from 2022 training snapshots with 2023 outcomes. Coverage means are the default because they already account for differences in cover. The pooled reference is a sensitivity check.

First express every measure as a loss. Use one minus concordance for ranking. For each metric, divide benchmark loss by the sum of model and benchmark losses and multiply by 100. A model with half the reference error earns 66.7 points. Equal errors earn 50, including two zero errors. Twice the reference error earns 33.3. Changing euros to cents leaves the score unchanged.

Multiply each score by its weight and sum. This bounded comparison avoids mixing currencies and probabilities. The transformation and decision weights are project choices. They are not an insurance industry standard. Related errors overlap, especially group WAPE and coverage bias. Compare the raw errors and test sensitivity before drawing a decision. A positive composite cannot validate five-year profitability, treatment effects or production readiness.
