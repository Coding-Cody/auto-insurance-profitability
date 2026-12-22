### Underwriting and models

1. **Why split frequency and severity?** Count and size have different drivers. A high-frequency book may have many inexpensive glass claims. Decomposition helps diagnose cost changes.
2. **Why Poisson?** Its log link predicts positive claim rates and supports exposure-weighted estimation.
3. **Why Gamma?** Positive skew and variance proportional to mean squared are plausible for positive averages. Inspect tails and residuals before relying on that assumption.
4. **Where does exposure enter?** Train on count divided by exposed years with exposed years as weight. Multiply predictions by observed time for reconciliation.
5. **What about overdispersion?** Holdout Pearson dispersion near 1.8 suggests Poisson intervals are narrow. Test negative binomial and grouped uncertainty estimates with further vintages.
6. **Why Tweedie?** Power 1.5 provides a direct annual loss benchmark including zeros. The two-part model slightly improves holdout deviance.
7. **How do you handle extremes?** Keep them in financial totals. Capping holdout rows at €25,000 would remove €1.88 million, a substantial understatement.
8. **How do you avoid leakage?** Transform only snapshot fields, learn preprocessing on training data and join outcomes exactly one year forward. Reserve development dates remain a limitation.
9. **What is renewal here?** An active origin remaining active in the next recorded year. Midterm cancellations and voluntary decisions are indistinguishable.
10. **What is censored?** A missing next calendar record, including every 2024 origin. These records do not become negative labels.
11. **Why check probability calibration?** Repeated probabilities compound in survival estimates. Correct ranking alone cannot ensure accurate budgets.
12. **Why use simpler models?** Similar or better validation scores, inspectable coefficients, small artifacts and exact additive explanations support review.

### Economics and testing

13. **How is LTV calculated?** Discount future contributions with conditional survival starting at one. Multiply the resulting conditional value by current probability once.
14. **How does retail LTV differ?** Insurance claims may arrive years after the premium and can exceed it. Use expected incurred costs and maturity reviews.
15. **How is inflation applied?** Grow loss cost independently from premium, beginning in year two. Each scenario replaces the trend.
16. **Can you validate five years?** No. Backtest the next year, stress later assumptions and build vintage cohorts as outcomes arrive.
17. **Can higher retention reduce profit?** Yes. A call can retain a loss-making policy or cost more than its incremental contribution.
18. **Is churn uplift?** Churn estimates baseline risk. Uplift compares the same eligible population under two interventions.
19. **How would you randomize?** Assign households within risk and value strata to standard service or an extra call. Preserve assignment even if unreachable.
20. **What is incremental profit?** Probability change times conditional value less contact cost under unchanged terms. If terms change compare treatment and control cash flows separately.
21. **Why is greedy optimal here?** Every contact consumes one slot and the same fee. Swapping a lower gain for a higher gain improves the feasible objective.
22. **Why leave money unused?** Exhausting funds on negative gains decreases profit. The capacity limit can bind first.
23. **How do you assess uplift models?** Estimate cumulative held-out treatment contrasts by rank. Use a separate confirmation trial before operational selection.
24. **What if conditional value is negative?** Keep standard service and exclude the account from this positive-value outreach strategy. Never use it for cancellation.

### Production and governance

25. **Why batch?** Upcoming renewals arrive in monthly cohorts. A fixed snapshot enables consistent scoring and replay.
26. **How would you use Azure ML?** Version inputs, run a managed job, register an approved bundle and schedule private batch inference. Azure is a design here.
27. **How do you detect drift?** Compare PSI, KS, missingness, coverage mix and predicted cost by vintage. Investigate source changes first.
28. **How do you handle delayed claims?** Compare cohorts at common development ages, track reserve revisions and reconcile to actuarial estimates.
29. **How do you evaluate financial calibration?** Divide exposure-weighted total forecast by total incurred loss. The holdout ratio is 0.965. Check segments and tails too.
30. **How do you assess fairness?** Audit subgroup errors, service access and contact rates with approved attributes. Review proxies and preserve universal routine service.
31. **How do you explain one prediction?** The waterfall adds centred contributions on the log or log-odds scale. Convert back to a rate or probability and discuss association only.
32. **What limits cross-market use?** Coverage law, claims handling, currency, distribution and vehicle mix differ. Canadian trends are scenario anchors only.
33. **What Canadian records would you request?** Dated renewal offers, effective and expiry dates, decisions, cancellation codes, known reserves, exposure, quotes and randomized contact outcomes.
34. **What changes before launch?** Refit on approved local data, independently validate, calibrate on recent vintages, run a controlled pilot and test rollback and access controls.
35. **Why might value ranking tie optimization?** When response and cost are constant and clipping does not bind, gain is a monotone function of conditional value.
