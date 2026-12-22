### 1. Translate a retention problem into underwriting economics

A marketing model often assigns a positive gross margin to another purchase. An insurance renewal creates a promise to pay uncertain future claims. A customer paying €500 can destroy value if expected claims are €430 and service plus commissions absorb 23% of premium. The expected contribution is €500 × 0.77 − €430 = −€45. An additional renewal in this situation increases volume while reducing expected contribution. This case only prioritizes extra service calls. Negative modelled value never changes coverage.

### 2. Define the clock first

A quote, a transaction and a year of exposure are different records. The workbook identifies the policy across calendar years. Verify uniqueness before joining. In sql/cohort.sql the join requires exactly the following year. A lead without that check could jump a gap. A missing next record may mean censoring. Treat 2024 status as a label for the 2023 origin, then use 2024 features separately to demonstrate scoring. A production version would replace calendar year-end with a fixed pre-expiry date and use event timestamps and as-of reserves.

### 3. Measure the denominator

Written premium is premium booked on contracts. Earned premium reflects the covered period. A vehicle insured for three months contributes about 0.25 exposed years. Two claims over a combined four years imply 0.5 claims per year. Pool counts and exposure before dividing. Averaging individual ratios overweights short periods. The Spanish field is total premium. Annualization assumes proportional earning. GISA explicitly supplies earned amounts and costs including adjustment expenses, so do not compare these ratios as identical definitions.

### 4. Price the expected claim burden

With exposure E, count N and incurred amount Y, frequency is ΣN/ΣE and severity is ΣY/ΣN. Their product is ΣY/ΣE. In src/train.py the Poisson mean rate is exp(Xβ). Fitting N/E with weight E gives the same coefficient objective as a count model with log E offset. Extra variability affects intervals and tail risk. The observed dispersion suggests heterogeneity and clustering.

Gamma uses positive continuous outcomes, a log mean and variance proportional to squared mean. Each positive policy contributes Y/N with weight N. Rows with counts but zero loss enter frequency. Multiply the positive mean by the share of claims in positive rows to restore the training denominator. This simplification assumes the share is constant. Check it across segments. Reported loss includes estimates for outstanding claims, so the latest year may develop.

A Tweedie compound Poisson–Gamma target with power between one and two allows both zeros and positive amounts in a single model. The benchmark uses 1.5. Compare on the same exposure-weighted loss scale. Heavy claims can reverse the ranking. The top 1% of holdout rows contribute 42.36% of losses. Report uncapped economics even when testing robust fits.

### 5. Judge probability and value separately

AUC measures ranking. Brier is the mean squared difference between probability and outcome. An overconfident ranking may still order accounts correctly while inflating projected survival. Review predicted versus observed in deciles and segments. A value of 0.8 means expected persistence among similar policies, with no claim that outreach changes it. The observed status includes cancellations for unknown reasons. Few transitions provide little support for a duration-dependent hazard model.

### 6. Walk through the discounted cash flows

Let q be current renewal probability and s the conditional annual continuation probability thereafter. Year j starts at one. Contribution is projected premium after expense and commission shares minus projected loss. Conditional value is Σ s^(j−1) × contribution_j / (1+d)^j. Expected value today is q times that sum. For three years of €50 contribution, no discount and q=s=0.8, the conditional sum is €122 and the pre-decision value is €97.60. tests/test_core.py reproduces the example. The first payment occurs at year-end.

### 7. Compare risk and response

At conditional value €400 and €8 cost, the call needs two percentage points of incremental persistence. Three points produce €4 net. Applying another 80% renewal multiplier would understate impact. The treatment contrast already describes the change in probability. src/economics.py clips probabilities to feasible bounds and selects positive gains until either capacity or floor(budget / fee) binds. Equal fees justify sorting by gain. With unequal costs solve a binary constrained allocation and check contact constraints independently.

### 8. Read the experiment like a campaign holdout

Assign usual service or an extra call before contact. Estimate the intention-to-treat difference using all assigned accounts. A T-learner estimates separate treatment and control probabilities. An S-learner includes assignment in one regression. Evaluate ranking on a separate sample using 2 × (2A−1) × outcome for equal randomization. Curve points are noisy. Lock a policy before confirming it prospectively. Report economic intervals after claims mature and monitor complaint and access measures immediately.

### 9. Explain deployment to three audiences

For finance, reconcile predicted and observed cost, then show what premium lag does to discounted profit. For operations, show the contact file and normal-service rule. For model risk, reconstruct the data cutoff, version, score, explanation and approval. A positive PSI is evidence of distribution movement. It cannot identify whether portfolio mix, a broken feed or changed behaviour caused the shift. Investigate before changing a model.
