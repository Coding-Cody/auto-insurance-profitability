import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

numeric = ["age", "log_vehicle", "log_premium", "claims", "log_loss", "exposure"]
cats = ["cover", "payment", "bonus", "fuel"]
required = [
    "id",
    "year",
    "age",
    "vehicle",
    "claims",
    "losses",
    "premium",
    "exposure",
] + cats


def features(d):
    if d.empty or not set(required) <= set(d) or d.id.duplicated().any():
        raise ValueError("Expected one complete snapshot per policy")
    amounts = d[["claims", "losses", "premium", "exposure"]]
    if (
        not np.isfinite(amounts).all().all()
        or (amounts < 0).any().any()
        or not d.exposure.between(0.000001, 1).all()
        or (d.premium <= 0).any()
        or (d.vehicle < 0).any()
        or (d.age < 0).any()
    ):
        raise ValueError("Review amounts and exposure")
    return d.assign(
        log_vehicle=np.log1p(d.vehicle),
        log_premium=np.log1p(d.premium / d.exposure),
        log_loss=np.log1p(d.losses),
    )[numeric + cats]


def transformer():
    return ColumnTransformer(
        [
            (
                "scale",
                make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True),
                    StandardScaler(),
                ),
                numeric,
            ),
            (
                "cat",
                make_pipeline(
                    SimpleImputer(strategy="constant", fill_value="Unknown"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
                cats,
            ),
        ],
        verbose_feature_names_out=False,
    )


def score(d, b):
    x = b["prep"].transform(features(d))
    out = d.reindex(columns=required + ["tenure", "earlier_claims"]).copy()
    out["annual"] = out.premium / out.exposure
    out["frequency"] = b["frequency"].predict(x)
    out["severity"] = b["severity"].predict(x) * b["paid"]
    out["cost"] = out.frequency * out.severity
    out["prob"] = b["renewal"].predict_proba(x)[:, 1]
    return out


def explain(d, b, task):
    # Exact interventional Shapley values in the linear predictor, grouped by input.
    x = b["prep"].transform(features(d))
    model = b[task]
    coef = model.coef_.ravel()
    z = pd.DataFrame(
        (x - b["center"]) * coef, columns=b["prep"].get_feature_names_out()
    )
    for k in cats:
        sub = z.filter(regex="^" + k + "_")
        z[k] = sub.sum(axis=1)
        z = z.drop(columns=sub.columns)
    return z, float(np.ravel(model.intercept_)[0] + b["center"] @ coef)
