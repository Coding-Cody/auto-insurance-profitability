import argparse, logging, joblib
import pandas as pd
from src.model import score
from src.economics import Terms, value, optimize


def batch(d, b, t=Terms()):
    if d.year.nunique() != 1:
        raise ValueError("Provide one snapshot year")
    x, _ = value(score(d, b), t)
    _, selected = optimize(x, t)
    x["recommendation"] = "Standard service"
    x.loc[selected.index, "recommendation"] = "Review optional call"
    x["reason"] = "Outside budget or capacity"
    x.loc[x.gain <= 0, "reason"] = "Cost exceeds expected benefit"
    x.loc[x.conditional <= 0, "reason"] = "No positive conditional value"
    x.loc[selected.index, "reason"] = "Positive gain within budget"
    x["version"] = "v1"
    x["scored_at"] = pd.Timestamp.now(tz="UTC")
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/sample.csv")
    parser.add_argument("--model", default="artifacts/v1.joblib")
    parser.add_argument("--output", default="artifacts/sample_scores.csv")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    result = batch(pd.read_csv(args.input), joblib.load(args.model))
    result.to_csv(args.output, index=False)
    logging.info("v1 scored %d rows to %s", len(result), args.output)
