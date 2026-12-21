### Local execution

Publisher ZIP → checksum → pandas validation → DuckDB window and next-year join → temporal development split → scikit-learn and LightGBM comparison → joblib v1 → parquet snapshots and MLflow file tracking → Streamlit and batch CSV.

The app reads cached predictions and reruns economics when inputs change. It does not train models or submit calls. MLflow records versioned metrics locally. Only load trusted joblib files. The monthly interface accepts one row per policy and requires period-close features. See data/sample.csv and artifacts/sample_scores.csv.

### Proposed Azure ML v2

Private Blob storage → versioned data asset → scheduled validation and scoring pipeline → approved model version on batch compute → restricted recommendation table → manual approval → randomized service ledger → outcome and drift review.

The monthly file arrives ahead of renewal. Batch provides a consistent cut, replay and reconciliation without an always-on endpoint. Use managed identity and separate read and write roles. Quarantine invalid rows and require complete reconciliation before release. Track challengers in shadow mode against identical matured outcomes. Require non-inferior calibration, value and subgroup review. Roll back by pinning the last approved version and rerunning the same snapshot. Archive expired versions under retention controls.

Examples in azure/ are proposals only. No resources were created.
