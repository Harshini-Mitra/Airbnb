"""Train a nightly-price model for one country and compare it with a simple baseline.

Usage: python src/train.py [country ...]      (default: every country in src/countries.py)
Writes models/<country>/lgbm.txt, reports/<country>/metrics.json, reports/<country>/shap_importance.csv,
       data/processed/<country>/predictions.parquet
Errors are in the country's own currency (the "_$" suffix in metric names means "money", not USD).
"""
from pathlib import Path
import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import GroupKFold

from countries import COUNTRIES

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

CATEGORICAL = ["state", "region", "room_type", "property_type", "neighbourhood_cleansed"]
NUMERIC = [
    "latitude", "longitude", "km_to_centre", "accommodates", "bedrooms", "beds", "bathrooms",
    "shared_bath", "n_amenities", "minimum_nights", "availability_365", "number_of_reviews",
    "reviews_per_month", "review_scores_rating", "review_scores_location",
    "review_scores_cleanliness", "host_is_superhost", "host_years",
    "calculated_host_listings_count", "instant_bookable",
] + [f"has_{k}" for k in ("pool", "hot_tub", "air_con", "free_parking", "wifi", "kitchen",
                        "washer", "bbq", "beach_access", "ocean_view", "pets_allowed", "fireplace")]
FEATURES = CATEGORICAL + NUMERIC

PARAMS = dict(
    objective="regression", learning_rate=0.05, num_leaves=63, min_child_samples=30,
    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1,
)


def metrics(price, pred_price) -> dict:
    err = pred_price - price
    return {
        "MAE_$": float(np.mean(np.abs(err))),
        "MedianAE_$": float(np.median(np.abs(err))),
        "MAPE_%": float(np.mean(np.abs(err) / price) * 100),
        "R2_log": float(1 - np.sum((np.log(pred_price) - np.log(price)) ** 2)
                        / np.sum((np.log(price) - np.log(price).mean()) ** 2)),
    }


def prep(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURES].copy()
    for c in CATEGORICAL:
        X[c] = X[c].astype("category")
    return X


def baseline_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Median price for the same region + room type + bedrooms, falling back to coarser groups."""
    pred = pd.Series(np.nan, index=test.index)
    for keys in (["region", "room_type", "bedrooms"], ["region", "room_type"], ["region"]):
        med = train.groupby(keys)["price"].median().rename("m")
        fill = test[keys].merge(med, left_on=keys, right_index=True, how="left")["m"]
        pred = pred.fillna(fill)
    return pred.fillna(train["price"].median()).values


def main(country: str) -> None:
    df = pd.read_parquet(PROCESSED / country / "listings_clean.parquet").reset_index(drop=True)
    models, reports = MODELS / country, REPORTS / country
    X, y = prep(df), df["log_price"].values

    # Group folds by host so a multi-listing host's near-identical listings
    # never sit in both train and test (that would flatter the score).
    groups = df["host_id"].values

    oof_model = np.zeros(len(df))
    oof_base = np.zeros(len(df))
    best_iters = []
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        dtr = lgb.Dataset(X.iloc[tr], y[tr])
        dva = lgb.Dataset(X.iloc[te], y[te])
        m = lgb.train(PARAMS, dtr, 3000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        best_iters.append(m.best_iteration)
        oof_model[te] = m.predict(X.iloc[te], num_iteration=m.best_iteration)
        oof_base[te] = baseline_predict(df.iloc[tr], df.iloc[te])

    df["pred_price"] = np.exp(oof_model)
    df["baseline_price"] = oof_base
    res = {
        "n_listings": len(df),
        "baseline": metrics(df.price.values, oof_base),
        "lightgbm": metrics(df.price.values, df.pred_price.values),
        "by_region": {
            r: {"n": len(g), **metrics(g.price.values, g.pred_price.values),
                "baseline_MAE_$": float(np.mean(np.abs(g.baseline_price - g.price)))}
            for r, g in df.groupby("region")
        },
    }

    # Final model on all data
    final = lgb.train(PARAMS, lgb.Dataset(X, y), int(np.mean(best_iters)))
    models.mkdir(parents=True, exist_ok=True); reports.mkdir(parents=True, exist_ok=True)
    final.save_model(str(models / "lgbm.txt"))

    sample = X.sample(5000, random_state=0)
    sv = shap.TreeExplainer(final).shap_values(sample)
    imp = pd.Series(np.abs(sv).mean(0), index=FEATURES).sort_values(ascending=False)
    imp.to_csv(reports / "shap_importance.csv", header=["mean_abs_shap_log_price"])

    df["value_gap_pct"] = (df.price / df.pred_price - 1) * 100
    df.to_parquet(PROCESSED / country / "predictions.parquet", index=False)
    (reports / "metrics.json").write_text(json.dumps(res, indent=2))

    print(f"== {COUNTRIES[country]['name']}")
    print(json.dumps({k: res[k] for k in ("n_listings", "baseline", "lightgbm")}, indent=2))
    print("\nTop 15 features (mean |SHAP| on log price):")
    print(imp.head(15).round(3).to_string())


if __name__ == "__main__":
    for c in sys.argv[1:] or list(COUNTRIES):
        main(c)
