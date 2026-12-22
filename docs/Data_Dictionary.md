### Policy grain and availability

Espinosa, Lledó and Atance (2026), [Mendeley v1](https://doi.org/10.17632/sw4jmdb2sm.1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Adaptations include lag construction, filtering, modelling and sampling. See the [article and four variable tables](https://pmc.ncbi.nlm.nih.gov/articles/PMC13234478/) and the source workbook in data/raw.

The catalogue says transaction. The file contains exactly one row per insured_id and calendar year. The workbook defines insured_id from a policy number. There is no reliable household key, offer, channel, renewal date, event sequence or cancellation cause. Use policy as the unit. All inputs below assume year-end availability, including reserves. Historic as-of valuations cannot be verified.

| Source | Application | Interpretation and controls |
|---|---|---|
| insured_id, year | id, year | Join and split only. Sequential IDs would leak vintage. |
| policy_status | eligibility, persist | Active now with positive exposure and premium. A next year = 1, C = 0, absent = unknown. No final status predictor. |
| policy_type | cover | TP liability, TPG includes glass, CC extended bundle, COMP_E or COMP_N comprehensive with or without excess. |
| payment_frequency, bonus_score, fuel_type | payment, bonus, fuel | Source categories one-hot encoded. Missing bucket and unknown handling. Review proxies for financial position. |
| vehicle_age, vehicle_value | age, vehicle | Numeric age and log(1 + value), median imputation and missing flags. Verify unusually old vehicles. |
| total_premium, total_exposure | annual | EUR divided by time on risk, then log(1 + annual). €200 over 0.5 years becomes €400. Partial periods amplify changes. |
| total_claims, total_incurred | claims, losses | Reported count and paid plus case reserves. Use current count and log(1 + loss). No future development adjustment. |
| prior_count, observed_years | earlier_claims, tenure | Prior observed row and count of observed years. Descriptive only. Missing history shown as zero. |
| Next totals | count_next, loss_next, years_next, premium_next | Following calendar year only for evaluation. Exclude zero time from rate metrics. |
| Model scores | prob, frequency, severity, cost | Active probability, claims per year, adjusted EUR per claim, annual EUR loss. |
| Economics | contribution, conditional, ltv, gain | Annual underwriting contribution, value if continued, pre-decision value and net optional contact benefit. |

Scale numeric features using training moments only. The 47-column source also contains liability subcomponents. Adding liability to its injury and damage breakdown would double count. Use published totals. Driver demographics, territory and brand are excluded. No synthetic claims or arbitrary Canadian joins.
