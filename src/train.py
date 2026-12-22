import json, time, joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import (
    PoissonRegressor,
    GammaRegressor,
    TweedieRegressor,
    LogisticRegression,
)
from sklearn import metrics as m
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from threadpoolctl import threadpool_limits
from src.model import features, transformer, score, explain, required
from src.clv_validation import training_means


def targets(d, task):
    w = d.years_next.to_numpy()
    if task == "renewal":
        return d.persist.to_numpy(), np.ones(len(d))
    if task == "severity":
        w = d.count_next.where(d.loss_next > 0, 0).to_numpy()
    num = (d.count_next if task == "frequency" else d.loss_next).to_numpy()
    return num / np.where(w > 0, w, 1), w


def evaluate(task, y, p, w):
    mask = w > 0
    y, p, w = y[mask], p[mask], w[mask]
    avg = lambda a: np.average(a, weights=w)
    result = dict(actual=avg(y), predicted=avg(p), ratio=avg(p) / avg(y))
    if task == "renewal":
        top = np.argsort(p)[: len(p) // 10]
        result.update(
            AUC=m.roc_auc_score(y, p),
            churn_AP=m.average_precision_score(1 - y, 1 - p),
            Brier=m.brier_score_loss(y, p),
            logloss=m.log_loss(y, p),
            precision10=1 - y[top].mean(),
            recall10=(1 - y[top]).sum() / (1 - y).sum(),
        )
    else:
        power = {"frequency": 1, "severity": 2, "cost": 1.5}[task]
        result.update(
            deviance=m.mean_tweedie_deviance(y, p, power=power, sample_weight=w),
            MAE=avg(abs(y - p)),
            RMSE=avg((y - p) ** 2) ** 0.5,
        )
    return result


@threadpool_limits.wrap(limits=2)
def train(h):
    h = h.dropna(subset=["persist"])
    a = h.query("year==2022 and id%5!=0")
    training_means(a).to_csv("artifacts/clv_benchmarks.csv", index=False)
    v = h.query("year==2022 and id%5==0")
    t = h.query("year==2023")
    sets = dict(train=a, validation=v, holdout=t)
    prep = transformer().fit(features(a))
    X = {s: prep.transform(features(d)) for s, d in sets.items()}
    b = dict(
        prep=prep,
        center=X["train"].mean(0),
        paid=a.loc[a.loss_next > 0, "count_next"].sum() / a.count_next.sum(),
    )
    options = dict(
        n_estimators=80,
        learning_rate=0.045,
        num_leaves=12,
        min_child_samples=150,
        n_jobs=2,
        random_state=42,
        verbosity=-1,
    )
    table = []
    pred = {}
    for task, glm, obj in [
        ("frequency", PoissonRegressor(alpha=0.02), "poisson"),
        ("severity", GammaRegressor(alpha=0.15), "gamma"),
        ("renewal", LogisticRegression(C=0.1, max_iter=500), "binary"),
        ("cost", TweedieRegressor(power=1.5, alpha=0.2, max_iter=400), "tweedie"),
    ]:
        y, w = targets(a, task)
        boost = (LGBMClassifier if task == "renewal" else LGBMRegressor)(
            objective=obj, **options
        )
        objective = {
            "frequency": "count:poisson",
            "severity": "reg:gamma",
            "cost": "reg:tweedie",
            "renewal": "binary:logistic",
        }[task]
        xgb = (XGBClassifier if task == "renewal" else XGBRegressor)(
            objective=objective,
            tree_method="hist",
            n_estimators=80,
            learning_rate=0.045,
            max_depth=3,
            min_child_weight=30,
            reg_lambda=10,
            random_state=42,
            n_jobs=2,
            **({"tweedie_variance_power": 1.5} if task == "cost" else {}),
        )
        models = {"Mean": None, "GLM": glm, "LightGBM": boost, "XGBoost": xgb}
        hybrids = {
            "Frequency × severity": "GLM",
            "XGBoost × Gamma": "XGBoost",
            "LightGBM × Gamma": "LightGBM",
        }
        if task == "cost":
            models.update(dict.fromkeys(hybrids))
        for name, model in models.items():
            if model is not None:
                model.fit(X["train"][w > 0], y[w > 0], sample_weight=w[w > 0])
            for s, d in sets.items():
                start = time.perf_counter()
                if name == "Mean":
                    p = np.full(len(d), np.average(y, weights=w))
                elif model is None:
                    frequency_model = hybrids[name]
                    p = (
                        pred["frequency", frequency_model, s]
                        * pred["severity", "GLM", s]
                        * b["paid"]
                    )
                else:
                    p = (
                        model.predict_proba(X[s])[:, 1]
                        if task == "renewal"
                        else model.predict(X[s])
                    )
                ms = 1000 * (time.perf_counter() - start)
                if task in ("frequency", "severity"):
                    pred[task, name, s] = p
                yt, wt = targets(d, task)
                table.append(
                    dict(
                        task=task,
                        model=name,
                        split=s,
                        n=int((wt > 0).sum()),
                        ms=ms,
                        **evaluate(task, yt, p, wt),
                    )
                )
        b[task] = glm
    mdf = pd.DataFrame(table)
    print(
        mdf.query("split!='train'")[
            ["task", "model", "split", "ratio", "deviance", "AUC", "Brier"]
        ]
        .round(4)
        .to_string(index=False)
    )
    mdf.to_csv("artifacts/metrics.csv", index=False)
    joblib.dump(b, "artifacts/v1.joblib")
    out = score(t, b)
    out = out.assign(
        actual=t.persist,
        actual_loss=t.loss_next,
        actual_count=t.count_next,
        weight=t.years_next,
        earned=t.premium_next,
    )
    out.to_parquet("artifacts/holdout.parquet", index=False)
    info = dict(
        overlap=len(set(t.id) & set(a.id)),
        paid=b["paid"],
        dispersion=float(
            (
                (t.count_next - out.frequency * out.weight) ** 2
                / (out.frequency * out.weight).replace(0, np.nan)
            ).mean()
        ),
        zero=float((t.count_next == 0).mean()),
        poisson_zero=float(np.exp(-out.frequency * out.weight).mean()),
        tail_share=float(
            t.loss_next.nlargest(int(len(t) * 0.01)).sum() / t.loss_next.sum()
        ),
        cap_impact=float((t.loss_next - t.loss_next.clip(upper=25000)).sum()),
    )
    Path("artifacts/diagnostics.json").write_text(json.dumps(info))
    print(info)
    for task in ["frequency", "severity", "renewal"]:
        pd.Series(
            b[task].coef_.ravel(),
            index=prep.get_feature_names_out(),
            name="coefficient",
        ).to_csv("artifacts/" + task + ".csv", index_label="Feature")
    return b


if __name__ == "__main__":
    train(pd.read_parquet("data/cohort.parquet"))
