### Planning inputs

| Input | Default | Reason and sensitivity |
|---|---|---|
| Horizon and discount | 5 years, 5% | Illustrative time preference. Try 1 or 3 years and 0–15%. |
| Premium | Current EUR per exposed year, +2% | No renewal quote. Explore −5% to +15%. No repricing authority assumed. |
| Cost | +2.65% annually | Arithmetic midpoint of [FSRA Appendix 2](https://www.fsrao.ca/industry/auto-insurance/regulatory-framework/guidance-auto-insurance/ontario-private-passenger-automobile-annual-review-based-industry-data-december-31-2025). Combined Ontario bounds −1.6% and +6.9% anchor sensitivity. No probability assigned. |
| Repair or theft | 30% or 15% affected | Illustrative mix using collision and comprehensive upper trends. Comprehensive includes non-theft causes. Do not stack shocks. |
| Expenses and commissions | 15% and 8% of premium | Illustrative marginal and allocated cost load. Vary independently. Excludes tax, capital, reinsurance and sunk acquisition outlay. |
| Future persistence | Repeat model probability | Shift −20 to +10 points, bounded to [0,1]. Conditional survival starts at one. |
| Monthly pool | 10,000 | Seeded sample from 147,349 active 2024 records. No observed renewal month. |
| Budget and service | €8,000, 800 calls, €8 each | Planning constraints only. Vary capacity, cost and budget including zero. Each policy consumes one slot. |
| Effect | +3 percentage points | Test −5 to +15 points. Probability is bounded. No premium or coverage changes. Exclude negative value or nonpositive response from optimized calls. |

In the separate RCT simulation, response starts at 1.5 points, adds six below 78% baseline, subtracts three above 90%, and includes Gaussian noise with 2.5 point standard deviation. Realized continuation multiplies conditional value plus €180 standard deviation noise. Each treatment costs €8. This generator is deliberately independent of the user scenario. It cannot validate the assumed response.
