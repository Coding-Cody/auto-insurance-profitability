### 60 seconds

“I built an independent auto renewal study around one decision. Which customers should receive a limited number of optional service calls? I used Spanish policy history to estimate claim costs and continued activity. I kept Canadian market evidence separate and used it to stress future margins. On 10,000 sample policies, assuming three points of response, 800 value-ranked calls would add roughly €4,841 after costs. Calling the highest cancellation risks would lose about €3,696. We have no observed response data. My recommendation is to test the service intervention with a randomized control and judge it on mature underwriting contribution.”

### Five minutes

Spend one minute on the executive summary. Point out the value-ranking tie. Spend one on Ontario experience and the different meanings of relative frequency and dollar loss cost. In the stress view compare baseline with adverse growth. In the optimizer take uplift to zero and show the budget remaining. Finish with one policy waterfall and the proposed trial.

### Fifteen minutes

Use the first five minutes above. Give two minutes to the policy-year join and the absence of exact renewal dates. Spend three on Poisson exposure, Gamma zeros and the Tweedie benchmark. Open the holdout calibration chart. Spend two on declining AUC and the distinction between score ranking and causal response. Use the remaining three to walk through €400 conditional value, €8 cost and a two-point break-even response. Explain how the trial would replace that assumption.

### Thirty minutes

Use the fifteen-minute walkthrough. Spend four more minutes on repeated policies, development of outstanding reserves, the top loss tail and why validation differed from holdout. Spend four on treatment assignment, independent evaluation and sample size. Spend four on batch scoring, MLflow, PSI and rollback. Reserve three for questions about Canadian transportability, approval gates and what local data you would request. Close by asking which uncertainty would most change the pilot decision.


### CLV accuracy · 90-second interview demonstration

“Before using a five-year forecast, I checked the first year we could observe. I froze the 2023 inputs and measured the discounted contribution of policies still active at the end of 2024. We have no exact renewal dates, so this leaves out partial-year cash flows on cancellations.

“My benchmark knows each policy's premium and uses historic average persistence and claim costs within each coverage. I used first-observed cohorts because this portfolio does not record acquisition channel. Across ten groups, the model reduced WAPE from 48.3% to 32.8%. Yet it underpredicted total contribution by €1.07 million. WAPE compares absolute group errors while the book gap sums signed misses. Better than the benchmark can still be too inaccurate for a finance commitment.

“Next I switch from segment budgeting to individual prioritization. Ranking carries 40% of the weight here. At 55.8% concordance the model trails the 57.0% reference. Even if its composite beats 50, I would validate individual targeting separately. My next step is to reconcile the continuing-policy loss experience with the all-exposure training population, then test optional outreach against a randomized control group.”

Switch to the pooled benchmark and show why the score rises. This illustrates benchmark sensitivity. Do not present the displayed points as a probability, a causal result or a five-year accuracy rate.
