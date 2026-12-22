from src import download
from src.build import build
from src.train import train
from src.ltv_study import run as study
from src.market import market
from src.trial import trial
from src.model import score, explain, required
from src.batch_score import batch
from src.economics import value, Terms, optimize, scenarios
import pandas as pd, json
from pathlib import Path


def demo(h, b):
    d = h.query("year==2024").sample(10000, random_state=42).reset_index(drop=True)
    sample = d[required + ["tenure", "earlier_claims"]].head(100)
    sample.to_csv("data/sample.csv", index=False)
    batch(sample, b).to_csv("artifacts/sample_scores.csv", index=False)
    x = score(d, b)
    x.to_parquet("artifacts/demo.parquet", index=False)
    for task in ["renewal", "frequency", "severity"]:
        z, base = explain(d, b, task)
        z.assign(base=base).to_parquet("artifacts/" + task + ".parquet", index=False)
    trial(value(x, Terms())[0])
    print(
        scenarios(x, Terms()).groupby("Scenario").last()[["Cumulative PV", "Negative"]]
    )
    print(optimize(value(x, Terms())[0], Terms())[0])


if __name__ == "__main__":
    h = build()
    b = train(h)
    demo(h, b)
    study(h, b)
    market()
