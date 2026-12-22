# Presenting the policy lifetime value case

### 60 seconds

“I started with a question a retention team faces every month. Which policyholders would justify the cost of an extra service call? The portfolio contains three years of Spanish motor insurance data. I built separate estimates of claim frequency, claim size and continued coverage, then combined them into discounted policy value.

“On the first observable year, the model improved group forecasts but ranked individual policies slightly worse than a simple coverage benchmark. That changes my recommendation. An illustrative 800-call campaign projects about €4,841 in net contribution if calls raise persistence by three percentage points. I'd test that assumption in a randomized pilot before committing the budget.”

### Five minutes · Main walkthrough

Use Business mode and the default scenario. Follow the Next links. Each step answers one question.

1. **Portfolio Overview · 30 seconds.** “The file has 354,140 policy-years and 185,678 policy IDs. Exposure measures the time insured. Average premium less claims per exposed year fell from about €153 to €103 before expenses. A renewal’s value depends on its future contribution.” Point out the 2024 full-book loss ratio of 74.7%. The 81.2% active rate refers to policies followed from 2023.
2. **Prediction Targets · 30 seconds.** “The policy ID links annual snapshots. It cannot identify a household or prove a renewal offer was accepted. I used next-year active status as a proxy. Claim count and claim size explain the expected cost of continued coverage.” Show the year split and introduce policy 126733.
3. **Model Selection · 45 seconds.** “Poisson describes the claim count objective. I tested it with a GLM and two tree methods. XGBoost reduced frequency deviance by 0.46% on validation. Holding Gamma claim size fixed, its annual loss cost advantage disappeared the next year. I kept the interpretable model and would retest on a fresh cohort.” Select Persistence. “Logistic regression edged ahead on validation, but its AUC fell from 0.684 to 0.626 in 2024. That matters when prioritizing individuals.”
4. **Customer Lifetime Value · 50 seconds.** “For policy 126733, €495.58 of premium covers €251.09 of expected losses and €113.98 of costs, leaving €130.51 in year one. If the policy renews, the five-year discounted value is €411.28. The current 82.5% persistence estimate brings the value before renewal to €339.51.” Follow the annual survival weights. The calculation uses the unrounded probability.
5. **Early LTV & Censoring · 50 seconds.** “I challenged the component approach with Ridge and XGBoost. For new policies with up to three months of exposure, Ridge won on validation but fell below the benchmark on the next year. The real data run out after two years.” Switch to Simulated · 60 months and open Right censoring. “To check the method, I hid future months. Treating missing profit as zero gave €370 per policy. Weighting observed months brought it to €438 against a known €450. The simulation tests the correction. Five-year accuracy in production remains unknown.”
6. **CLV Accuracy · 45 seconds.** “This historical test steps back one year. Group WAPE improved from 48.3% to 32.8%, but total contribution was underpredicted by €1.07 million. Value concordance was 55.8% versus 57.0% for the coverage benchmark. This later-year test covers the first projected year.”
7. **Retention Optimization · 50 seconds.** “An extra renewal is worth the conditional €411.28. Three points of assumed response make the benefit €12.34, or €4.34 after the call. Across the sample, value and profit ranking tie under these assumptions.” Set uplift to zero. The optional campaign stops. Restore the default and finish with the randomized pilot proposal.

### Fifteen minutes

Start with the five-minute case. Add two minutes on Data Pipeline & Quality for eligibility and censoring. Spend three minutes on exposure weighting, positive severity and zero-cost reports in Loss Cost Modelling. Use two minutes for the CLV accuracy discussion below. Finish with three minutes on experiment assignment, guardrails and delayed loss outcomes.

### Thirty minutes

Extend the fifteen-minute version with four minutes on calibration, claim development and repeated policies. Spend three minutes on Model Explainability and the Individual Policy Explorer. Use three minutes for the separate Canadian analysis, three for batch operations and monitoring, and two for questions.

### Canadian market analysis · Optional follow-up

Open this path when asked how the case relates to Canadian insurance. Ontario industry experience describes local premium and loss cost trends. IBC indices compare relative vehicle experience without exposure weights. FSRA ranges motivate the scenario choices. The Market Stress Testing page applies those growth assumptions to the same Spanish policies and euro cash flows. There is no Canadian policy-level validation. A local rollout would need dated offers, local claims histories and intervention results.

### CLV accuracy · 90-second interview demonstration

“Before using a five-year forecast, I checked the first observable year. I froze the 2023 inputs and measured the discounted contribution of policies still active at the end of 2024. Exact renewal dates are unavailable. This proxy leaves out partial-year cash flows on cancellations.

“My benchmark knows each policy's premium and uses historic average persistence and claim costs within each coverage. I used first-observed cohorts because this portfolio does not record acquisition channel. Across ten groups, the model reduced WAPE from 48.3% to 32.8%. Yet it underpredicted total contribution by €1.07 million. WAPE compares absolute group errors while the book gap sums signed misses. Better than the benchmark can still be too inaccurate for a finance commitment.

“Next I switch from segment budgeting to individual prioritization. Ranking carries 40% of the weight here. At 55.8% concordance the model trails the 57.0% reference. Even if its composite beats 50, I would validate individual targeting separately. My next step is to reconcile the continuing-policy loss experience with the all-exposure training population, then test optional outreach against a randomized control group.”

Switch to the pooled benchmark and show why the score rises. This illustrates benchmark sensitivity. Do not present the displayed points as a probability, a causal result or a five-year accuracy rate.
