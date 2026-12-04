"""Train the browser app's price model for each country and export it, with map data, for app/.

The app model uses only what a visitor can type in (location, size, amenities),
so it leaves out review and host features. Its trees are exported as compact JSON
that app/index.html evaluates in the browser.

Usage: python src/export_app.py [country ...]   (default: every country; always rewrites app/data/countries.json)
Writes app/data/<country>/model.json, app/data/<country>/listings.csv, app/data/countries.json
"""
from pathlib import Path
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
import sys

from countries import COUNTRIES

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
    "state": "State or province", "shared_bath": "Shared bathroom", "instant_bookable": "Instant booking",
    "number_of_reviews": "Number of reviews", "host_is_superhost": "Superhost",
    **{f"has_{a}": a.replace("_", " ").capitalize() for a in ["pool", "hot_tub", "air_con", "free_parking", "wifi", "kitchen", "washer", "bbq", "beach_access", "ocean_view", "pets_allowed", "fireplace"]},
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


MAP_MAX = 70000  # most listings drawn on the map per country; above this a random sample is shown


def auto_presets(regions: list) -> list:
    """Example listings built from the data: the biggest regions, each with its busiest area."""
    big = sorted(regions, key=lambda r: -r["n"])
    shapes = [("1-bed apartment", "Entire home/apt", "Apartment / unit", 2, 1, 1, 1, 0, ["wifi", "kitchen", "washer"]),
              ("family house", "Entire home/apt", "House", 6, 3, 3, 2, 0, ["wifi", "kitchen", "washer", "free_parking"]),
              ("private room", "Private room", "Apartment / unit", 2, 1, 1, 1, 1, ["wifi", "kitchen"]),
              ("2-bed apartment", "Entire home/apt", "Apartment / unit", 4, 2, 2, 1, 0, ["wifi", "kitchen", "washer", "air_con"])]
    out = []
    for i, shape in enumerate(shapes):
        r = big[i % len(big)]
        hood = r["hoods"][0][0] if len(big) > 1 else r["hoods"][min(i, len(r["hoods"]) - 1)][0]
        place = (r["region"] if len(big) > 1 else hood)
        for suffix in (" Ku", " District", " City"):  # "Shinjuku Ku" -> "Shinjuku"
            place = place[: -len(suffix)] if place.endswith(suffix) else place
        out.append([f"{place} {shape[0]}", r["region"], hood, *shape[1:]])
    return out


def export(country: str) -> dict:
    cfg = COUNTRIES[country]
    df = pd.read_parquet(ROOT / "data" / "processed" / country / "listings_clean.parquet").reset_index(drop=True)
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
    print(f"{cfg['name']}: app model CV MAE {cfg['symbol']}{mae:.0f}, MAPE {mape:.1f}%, trees {int(np.mean(iters))}")

    final = lgb.train(PARAMS, lgb.Dataset(X, y), int(np.mean(iters)))
    trees = [compact_tree(t["tree_structure"], FEATURES, cats) for t in final.dump_model()["tree_info"]]

    # Areas per region with their medians, for the dropdowns and comparisons
    regions = []
    for region, g in df.groupby("region"):
        hoods = g.groupby("neighbourhood_cleansed")["price"].agg(["median", "count"]).sort_values("count", ascending=False)
        hoods = hoods[hoods["count"] >= min(15, hoods["count"].max())]
        regions.append({
            "state": str(g["state"].iloc[0] or ""), "region": region, "n": int(len(g)), "median": float(g.price.median()),
            "hoods": [[h, int(r["count"]), float(r["median"])] for h, r in hoods.iterrows()],
        })

    presets = [p for p in cfg["presets"]
               if any(r["region"] == p[1] and any(h[0] == p[2] for h in r["hoods"]) for r in regions)]
    if len(presets) < len(cfg["presets"]):
        print(f"  warning: {len(cfg['presets']) - len(presets)} configured presets not found in the data, dropped")
    presets = presets or auto_presets(regions)

    # Hero captions: stats for the focus region and the area in the last zoom view, from all listings
    lon0, lat0, span = cfg["views"][2][:3]
    k = np.cos(np.radians(lat0))
    near = df[(np.abs(df.latitude - lat0) < span / 2) & (np.abs(df.longitude - lon0) * k < span / 2)]
    focus = next(r for r in regions if r["region"] == cfg["focus_region"])

    full = json.loads((ROOT / "reports" / country / "metrics.json").read_text())
    shap_imp = pd.read_csv(ROOT / "reports" / country / "shap_importance.csv", index_col=0).iloc[:, 0]
    am_rank = [i for i, f in enumerate(shap_imp.index) if f.startswith("has_")]

    model = {
        "features": FEATURES, "categorical": CATEGORICAL, "cats": cats, "trees": trees, "amenities": AMENITIES,
        # Typical miss: middle 50% of log residuals, so the app can show a likely range
        "resid_q25": float(np.quantile(resid, 0.25)), "resid_q75": float(np.quantile(resid, 0.75)),
        "cv": {"mae": round(mae), "mape": round(mape, 1), "n": int(len(df))},
        "regions": regions, "property_groups": cats["property_group"], "room_types": cats["room_type"],
        "full_model": {k2: {m: round(v, 2) for m, v in full[k2].items()} for k2 in ("baseline", "lightgbm")},
        "drivers": [[FRIENDLY.get(f, f), round(float(v), 4)] for f, v in shap_imp.head(10).items()],
        "top_amenity": [FRIENDLY.get(shap_imp.index[am_rank[0]], ""), am_rank[0] + 1] if am_rank else None,
        "presets": presets,
        "focus": {"region": focus["region"], "n": focus["n"], "median": focus["median"]},
        "focus_area": {"n": int(len(near)), "median": float(near.price.median()) if len(near) else None},
    }
    out = APP / "data" / country
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.json").write_text(json.dumps(model, separators=(",", ":")))

    # Map points: region index, lat, lon, price, area. Large countries get a random sample.
    ridx = {r["region"]: i for i, r in enumerate(regions)}
    pts = pd.DataFrame({
        "r": df.region.map(ridx), "lat": df.latitude.round(4), "lon": df.longitude.round(4),
        "p": df.price.round().astype(int), "h": df.neighbourhood_cleansed,
    })
    if len(pts) > MAP_MAX:
        pts = pts.sample(MAP_MAX, random_state=0)
    pts.to_csv(out / "listings.csv", index=False)

    # Parity sample for checking the browser evaluator (not committed)
    sample = X.sample(300, random_state=1)
    rows = [{c: (str(v) if c in CATEGORICAL else (None if pd.isna(v) else float(v))) for c, v in r.items()}
            for _, r in sample.iterrows()]
    (ROOT / "reports" / country / "parity.json").write_text(json.dumps({"rows": rows, "pred": final.predict(sample).tolist()}))
    print(f"  model.json {(out / 'model.json').stat().st_size / 1e6:.2f} MB, listings.csv {(out / 'listings.csv').stat().st_size / 1e6:.2f} MB ({len(pts):,} points)")

    return {"slug": country, "name": cfg["name"], "currency": cfg["currency"], "symbol": cfg["symbol"],
            "views": cfg["views"], "region_word": cfg.get("region_word", "cities"), "n": int(len(df)), "n_regions": len(regions), "map_n": int(len(pts)),
            "n_files": len(list((ROOT / "data" / "raw" / country).glob("*.csv.gz")))}


def main(countries: list) -> None:
    index_path = APP / "data" / "countries.json"
    index = {c["slug"]: c for c in json.loads(index_path.read_text())} if index_path.exists() else {}
    for c in countries:
        index[c] = export(c)
    ordered = [index[c] for c in COUNTRIES if c in index]
    index_path.write_text(json.dumps(ordered, separators=(",", ":"), ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:] or list(COUNTRIES))
