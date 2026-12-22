# Auto Insurance Customer Profitability & Renewal Optimization

The seven-step case study begins with the Spanish portfolio, defines the prediction targets, compares candidate models, values a policy, challenges the projection with early-history models, checks the first observable year and concludes with the optional outreach decision. Follow policy 126733 from its snapshot to the call recommendation. The Executive Summary is a shortcut for a short business review.

The Canadian market path connects Ontario experience and vehicle indices to financial stress testing. The Data & model details and Testing & operations sections support follow-up questions.

![Portfolio overview](docs/desktop.png)
![Model comparison](docs/model-selection.png)
![Policy lifetime value](docs/valuation.png)
![Financial comparison](docs/charts.png)

[Mobile layout](docs/mobile.png) · [Business brief](docs/Executive_Summary.md) · [Interview walkthrough](docs/Interview_Walkthrough.md) · [35 interview questions](docs/Technical_Interview_QA.md) · [Learning guide](docs/Project_Learning_Guide.md)

## CLV accuracy

Open **CLV Accuracy** from the executive summary or the policy lifetime value page. The historical backtest compares the first discounted year with a continuation proxy for 105,355 policies. It uses fixed assumptions so changing a future scenario cannot change historical performance.

On 2024 outcomes, group WAPE was 32.8% against 48.3% using coverage averages. Estimated value was €1.98 million against a €3.04 million proxy. Pairwise value concordance trailed the reference at 55.8% versus 57.0%. Review these misses before interpreting the three decision scores. [Definitions, weights and caveats](docs/CLV_Accuracy.md).

## Early LTV and right censoring

Open **Early LTV & Censoring** for direct XGBoost and Ridge forecasts, one-year temporal testing, a two-year within-vintage comparison and a separate simulated monthly experiment. Select a decision to compare validation choices, then inspect held-out errors. In the simulation, open Five-year LTV to follow one policy over time. [Study design and assumptions](docs/Early_LTV.md).

The full pipeline builds these tables. With build dependencies, the raw motor file, prepared cohort and fitted component models in place, run `python -m src.ltv_study` to regenerate just this study. Deploy all eight `artifacts/ltv_*.csv` files with the app. XGBoost is a build dependency only.

## Decision and evidence

With illustrative fees of €8, 800 calls, 10,000 policies and a three-point response, expected additional renewals are 24. The model projects €4,841 net versus −€3,696 under churn-first selection. Ranking by conditional value ties the profit rule. An adverse scenario reduces expected five-year contribution from €534,584 to −€137,034. These results depend on simulated response, forecast assumptions and imperfect predictions.

On 2024 outcomes, two-part cost deviance is 88.046 versus 93.574 for the portfolio mean. Predicted incurred cost is 96.47% of actual. Logistic persistence AUC is 0.626 and Brier 0.1468. The target is continued active status, with cancellations of unknown cause. The trial is synthetic and separate from the budget calculator. Its overall point estimate is −€0.94 per treatment despite higher persistence. Test the intervention before rollout.

## Local review on Windows

From the insurance_profitability folder, use Python 3.12. For the current machine, run **.\review.ps1** in PowerShell. The script uses an existing environment and listens on localhost. For a portable setup use these commands.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8541
~~~

The normal dashboard needs the included artifacts and no training. Open http://127.0.0.1:8541. Keep the server running while testing. The portable vehicle explorer uses artifacts/vehicle_summary.csv. It shows the median for each model year and power type or body style when at least five vehicle rows have a published index. The local make and model detail file stays out of Git.

## Reproduction

Run from this directory. Use a shell with curl and access to the public hosts. The pipeline verifies the original CSV and workbook hashes, rebuilds the DuckDB cohort, fits all models, evaluates, scores the sample, simulates the RCT and extracts market tables. Seed 42 fixes the sample and model stochasticity. The FSRA table and GISA financial exhibit are reviewed transcriptions checked into artifacts. They require manual verification when reports change.

~~~powershell
python -m pip install -r requirements-build.txt
python -m src.download
python -m src.pipeline
python -m src.track
python -m src.batch_score --input data/sample.csv --output artifacts/sample_scores.csv
python -m unittest discover -s tests
python -m tests.ui
python -m tests.interview
python tests/browser.py
python tests/flow.py 8541
~~~

The Streamlit checks cover both viewing modes, including a simulated cloud setup without individual vehicle records. The browser test requires Chrome and the running server on port 8541. For the responsive layout checks, launch on port 8546 and run python tests/layout.py. For training only, run python -m src.build followed by python -m src.train. The batch command accepts one trusted v1 bundle and one snapshot. See [field definitions](docs/Data_Dictionary.md). Only load trusted joblib artifacts. For MLflow the local file backend is enabled explicitly. No remote tracing or deployment is required.

## Source register

Accessed 21 December 2026. No Allstate data. Keep markets and currencies separate.

| Source | Unit and licence | Role |
|---|---|---|
| Espinosa, Lledó & Atance (2026), [Mendeley v1](https://doi.org/10.17632/sw4jmdb2sm.1), [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13234478/) | 354,140 Spanish policy-years, 2022–24, 47 fields, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Reconstructed annual history, model fitting, derived extracts and figures. One coherent portfolio supplies both cost and persistence. Other portfolios would not resolve this book's missing renewal events. |
| [IBC How Cars Measure Up](https://www.ibc.ca/insurance-basics/auto/how-cars-measure-up) | 2026 workbook, 5,836 populated vehicle rows, model years 1998–2026 | Index data with average 100. Coverage-specific suppression, no exposure weights. Read-only local processing. |
| [GISA Ontario](https://www.gisa.ca/StatisticalInformation) | [Definitions](https://www.gisa.ca/Documents/View/2348), [actual losses](https://www.gisa.ca/Documents/View/6325) and [P&L](https://www.gisa.ca/Documents/View/6014) | 60 annual coverage rows for 2021–25 and three 2023–25 financial rows. CAD only. Do not sum overlapping coverage categories. |
| [FSRA annual review](https://www.fsrao.ca/industry/auto-insurance/regulatory-framework/guidance-auto-insurance/ontario-private-passenger-automobile-annual-review-based-industry-data-december-31-2025) | 2025 year-end data, December 2026 guidance, six benchmark ranges | Scenario anchors. Applied hypothetically to Spanish forecasts. |
| Local synthetic assignment | 40,000 draws, no observed outreach | Method demonstration. No real treatment effect inferred. |

Canadian sources are public reports. Open redistribution rights were not established. Keep original files private and check permissions for derived tables and the portfolio contact card before external publication.

## Deployment and limitations

[Architecture](docs/Architecture.md) · [Model cards](docs/Model_Cards.md) · [Assumptions](docs/Business_Assumptions.md) · [Progress](PROGRESS.md)

For Streamlit Community Cloud, use this folder as the repository root, set app.py as the entry file and Python 3.12. Include the app, utils, src, docs, requirements.txt, .streamlit/config.toml and approved compact artifacts. Exclude local environment folders, raw data, tracking runs, model binaries and secrets. Confirm authorization for the photo and contact information before publishing. The vehicle tab uses the included group summaries. Individual makes and models are available only where the local IBC extract exists. No cloud instance was provisioned.

Limitations include recurring policy IDs across time, unverified availability of historic reserves, short exposures, no exact renewal dates or customer relationships, no local Canadian policy model, and insufficient observed periods to validate a five-year forecast. Operational recommendations always require human review.
