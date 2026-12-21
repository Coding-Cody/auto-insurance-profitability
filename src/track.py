import mlflow, csv, json
from pathlib import Path
import os

os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
mlflow.set_tracking_uri(Path("mlruns").resolve().as_uri())
mlflow.set_experiment("Auto persistence and cost")
with mlflow.start_run(run_name="v1") as run:
    mlflow.log_params(
        dict(
            seed=42,
            origin=2022,
            holdout=2024,
            poisson_alpha=0.02,
            gamma_alpha=0.15,
            logistic_C=0.1,
        )
    )
    for row in csv.DictReader(open("artifacts/metrics.csv", encoding="utf8")):
        prefix = "_".join([row.pop(k) for k in ("task", "model", "split")]).replace(
            " × ", "_"
        )
        mlflow.log_metrics({prefix + "_" + k: float(v) for k, v in row.items() if v})
    for file in ["v1.joblib", "audit.json", "diagnostics.json", "metrics.csv"]:
        mlflow.log_artifact("artifacts/" + file)
    Path("artifacts/run.json").write_text(
        json.dumps(dict(run=run.info.run_id, version="v1"))
    )
