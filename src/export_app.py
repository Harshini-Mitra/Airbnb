"""Train the browser app's price model and export it, with map data, for app/.

The app model uses only what a visitor can type in (location, size, amenities),
so it leaves out review and host features. Its trees are exported as compact JSON
that app/index.html evaluates in the browser.

Usage: python src/export_app.py
Writes app/model.json, app/listings.csv
"""
from pathlib import Path
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "listings_clean.parquet"
APP = ROOT / "app"

AMENITIES = ["pool", "hot_tub", "air_con", "free_parking", "wifi", "kitchen",
             "washer", "bbq", "beach_access", "ocean_view", "pets_allowed", "fireplace"]
CATEGORICAL = ["region", "neighbourhood_cleansed", "room_type", "property_group"]
NUMERIC = ["accommodates", "bedrooms", "beds", "bathrooms", "shared_bath"] + [f"has_{a}" for a in AMENITIES]
FEATURES = CATEGORICAL + NUMERIC
FRIENDLY = {
    "bedrooms": "Bedrooms", "neighbourhood_cleansed": "Neighbourhood", "property_type": "Property type",
    "accommodates": "Guests it sleeps", "bathrooms": "Bathrooms", "reviews_per_month": "Reviews per month",
    "minimum_nights": "Minimum stay", "calculated_host_listings_count": "Host's number of listings",
    "review_scores_location": "Location rating", "n_amenities": "Number of amenities",
    "review_scores_rating": "Overall rating", "review_scores_cleanliness": "Cleanliness rating",
    "has_pool": "Pool", "availability_365": "Days available per year", "region": "Region",
    "room_type": "Entire place vs room", "latitude": "Latitude", "longitude": "Longitude",
    "km_to_centre": "Distance to centre", "beds": "Beds", "host_years": "Host experience",
}
PARAMS = dict(objective="regression", learning_rate=0.06, num_leaves=31, min_child_samples=40,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              max_cat_to_onehot=8, cat_smooth=20, verbose=-1)


def property_group(pt: pd.Series) -> pd.Series:
    p = pt.str.lower().fillna("")
    out = pd.Series("Other", index=pt.index)
    for label, keys in [
        ("Apartment / unit", ["rental unit", "condo", "serviced apartment", "loft", "aparthotel"]),
        ("House", ["home", "house"]),
        ("Townhouse", ["townhouse"]),
        ("Guesthouse / guest suite", ["guesthouse", "guest suite", "bungalow", "granny"]),
        ("Villa", ["villa"]),
        ("Cottage / cabin", ["cottage", "cabin", "chalet", "farm stay", "tiny home"]),
        ("Hotel / B&B", ["hotel", "bed and breakfast", "hostel", "resort"]),
    ]:
        out[p.str.contains("|".join(keys)) & (out == "Other")] = label
    return out


def compact_tree(node: dict, feats: list, cats: dict) -> list:
    """Flatten a LightGBM tree into nested arrays:
    leaf -> number; split -> [feature_idx, threshold_or_codes, default_left, missing_type, left, right]."""
    if "leaf_value" in node:
        return round(node["leaf_value"], 6)
    f = node["split_feature"]
    if node["decision_type"] == "==":
        thr = [int(c) for c in str(node["threshold"]).split("||")]
    else:
        thr = node["threshold"]
    mt = {"None": 0, "Zero": 1, "NaN": 2}[node["missing_type"]]
    return [f, thr, int(node["default_left"]), mt,
            compact_tree(node["left_child"], feats, cats), compact_tree(node["right_child"], feats, cats)]


def main() -> None:
    df = pd.read_parquet(DATA).reset_index(drop=True)
    df["property_group"] = property_group(df["property_type"])
    df["bathrooms"] = df["bathrooms"].fillna(1)
    for c in ["bedrooms", "beds"]:
        df[c] = df[c].fillna(df["accommodates"].clip(upper=8) / 2).round()

    X = df[FEATURES].copy()
    cats = {}
    for c in CATEGORICAL:
        X[c] = X[c].astype("category")
        cats[c] = list(X[c].cat.categories)
    y = df["log_price"].values

    oof = np.zeros(len(df)); iters = []
    for tr, te in GroupKFold(5).split(X, y, df["host_id"]):
        m = lgb.train(PARAMS, lgb.Dataset(X.iloc[tr], y[tr]), 2000,
                      valid_sets=[lgb.Dataset(X.iloc[te], y[te])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        iters.append(m.best_iteration)
        oof[te] = m.predict(X.iloc[te], num_iteration=m.best_iteration)
    resid = y - oof
    mae = float(np.mean(np.abs(np.exp(oof) - df.price)))
    mape = float(np.mean(np.abs(np.exp(oof) - df.price) / df.price) * 100)
    print(f"App model CV: MAE ${mae:.0f}, MAPE {mape:.1f}%, trees {int(np.mean(iters))}")

    final = lgb.train(PARAMS, lgb.Dataset(X, y), int(np.mean(iters)))
    dump = final.dump_model()
    trees = [compact_tree(t["tree_structure"], FEATURES, cats) for t in dump["tree_info"]]

    # Neighbourhoods per region with their medians, for the dropdowns and comparisons
    regions = []
    for (state, region), g in df.groupby(["state", "region"]):
        hoods = (g.groupby("neighbourhood_cleansed")["price"].agg(["median", "count"])
                 .query("count >= 15").sort_values("count", ascending=False))
        regions.append({
            "state": state, "region": region, "n": int(len(g)), "median": float(g.price.median()),
            "hoods": [[h, int(r["count"]), float(r["median"])] for h, r in hoods.iterrows()],
        })

    model = {
        "features": FEATURES, "categorical": CATEGORICAL, "cats": cats, "trees": trees,
        "amenities": AMENITIES,
        # Typical miss: middle 50% of log residuals, so the app can show a likely range
        "resid_q25": float(np.quantile(resid, 0.25)), "resid_q75": float(np.quantile(resid, 0.75)),
        "cv": {"mae": round(mae), "mape": round(mape, 1), "n": int(len(df))},
        "regions": regions,
        "property_groups": cats["property_group"],
        "room_types": cats["room_type"],
    }
    # Story data from the full model (src/train.py): accuracy and top price drivers
    full = json.loads((ROOT / "reports" / "metrics.json").read_text())
    model["full_model"] = {k: {m: round(v, 2) for m, v in full[k].items()} for k in ("baseline", "lightgbm")}
    shap_imp = pd.read_csv(ROOT / "reports" / "shap_importance.csv", index_col=0).iloc[:, 0]
    model["drivers"] = [[FRIENDLY.get(f, f), round(float(v), 4)] for f, v in shap_imp.head(10).items()]

    APP.mkdir(exist_ok=True)
    (APP / "model.json").write_text(json.dumps(model, separators=(",", ":")))

    # Map points: region index, lat, lon, price
    ridx = {r["region"]: i for i, r in enumerate(regions)}
    pts = pd.DataFrame({
        "r": df.region.map(ridx), "lat": df.latitude.round(4), "lon": df.longitude.round(4),
        "p": df.price.round().astype(int), "h": df.neighbourhood_cleansed,
    })
    pts.to_csv(APP / "listings.csv", index=False)

    # Parity sample for the JS check
    sample = X.sample(300, random_state=1)
    rows = [{c: (str(v) if c in CATEGORICAL else (None if pd.isna(v) else float(v)))
             for c, v in r.items()} for _, r in sample.iterrows()]
    (ROOT / "reports" / "parity.json").write_text(json.dumps(
        {"rows": rows, "pred": final.predict(sample).tolist()}))
    for f in ["model.json", "listings.csv"]:
        print(f, f"{(APP / f).stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
