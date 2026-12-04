"""Combine one country's Inside Airbnb files into one clean table.

Usage: python src/clean.py [country ...]      (default: every country in src/countries.py)
Reads  data/raw/<country>/<state>_<region>.csv.gz
Writes data/processed/<country>/listings_clean.parquet
Prices stay in the country's own currency.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

from countries import COUNTRIES, REGION_NAMES

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

# Amenities worth flagging individually (matched case-insensitively as substrings)
KEY_AMENITIES = {
    "pool": "pool",
    "hot_tub": "hot tub",
    "air_con": "air conditioning",
    "free_parking": "free parking",
    "wifi": "wifi",
    "kitchen": "kitchen",
    "washer": "washer",
    "bbq": "bbq",
    "beach_access": "beach",
    "ocean_view": "ocean view",
    "pets_allowed": "pets allowed",
    "fireplace": "fireplace",
}

KEEP = [
    "id", "host_id", "latitude", "longitude", "neighbourhood_cleansed", "property_type",
    "room_type", "accommodates", "bedrooms", "beds", "bathrooms", "bathrooms_text",
    "amenities", "price", "minimum_nights", "availability_365",
    "number_of_reviews", "number_of_reviews_ltm", "reviews_per_month",
    "review_scores_rating", "review_scores_location", "review_scores_cleanliness",
    "host_is_superhost", "host_since", "calculated_host_listings_count",
    "instant_bookable", "last_review", "last_scraped",
    "region_name", "region_parent_name",  # New Zealand uses these in place of neighbourhoods
]


def parse_money(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")


def parse_baths(text: pd.Series) -> pd.Series:
    t = text.fillna("").str.lower()
    num = pd.to_numeric(t.str.extract(r"([\d.]+)")[0], errors="coerce")
    num = num.where(~t.str.contains("half"), 0.5)
    return num


def load_region(path: Path, cfg: dict) -> pd.DataFrame:
    stem = path.name.replace(".csv.gz", "")
    state, region = stem.split("_", 1) if "_" in stem else ("", stem)
    df = pd.read_csv(path, low_memory=False, usecols=lambda c: c in KEEP)
    df["state"] = state.upper()
    df["region"] = REGION_NAMES.get(region, region.replace("-", " ").title())
    if cfg["region_level"] == "region_parent_name":
        # New Zealand: district as region, ward as area
        df["region"] = df["region_parent_name"]
        ward = df["region_name"].fillna("Unknown ward")
        df["neighbourhood_cleansed"] = ward.where(ward != "Area Outside Ward", df["region"] + " (outside wards)")
    df = df.drop(columns=[c for c in ("region_name", "region_parent_name") if c in df])
    # Some cities label neighbourhoods with ZIP codes: keep every label as text
    df["neighbourhood_cleansed"] = df["neighbourhood_cleansed"].map(lambda v: v if pd.isna(v) else str(v).strip())
    return df


def main(country: str) -> None:
    cfg = COUNTRIES[country]
    files = sorted((RAW / country).glob("*.csv.gz"))
    if not files:
        print(f"{country}: no raw files, run src/download.py first"); return
    df = pd.concat([load_region(f, cfg) for f in files], ignore_index=True)
    df = df[df["region"].notna() & df["neighbourhood_cleansed"].notna()]
    n_raw = len(df)

    df["price"] = parse_money(df["price"])
    df["bathrooms"] = df["bathrooms"].fillna(parse_baths(df["bathrooms_text"]))
    df["shared_bath"] = df["bathrooms_text"].fillna("").str.contains("shared", case=False).astype(int)

    # Amenities: JSON list of strings
    am = df["amenities"].fillna("[]").apply(
        lambda s: [a.lower() for a in json.loads(s)] if s.startswith("[") else []
    )
    df["n_amenities"] = am.str.len()
    for col, needle in KEY_AMENITIES.items():
        df[f"has_{col}"] = am.apply(lambda lst, n=needle: int(any(n in a for a in lst)))

    for c in ["host_is_superhost", "instant_bookable"]:
        df[c] = (df[c] == "t").astype(int)

    scraped = pd.to_datetime(df["last_scraped"], errors="coerce")
    df["host_years"] = (scraped - pd.to_datetime(df["host_since"], errors="coerce")).dt.days / 365.25
    df["days_since_review"] = (scraped - pd.to_datetime(df["last_review"], errors="coerce")).dt.days

    # Distance (km) to the region's listing-weighted centre: a proxy for "how central"
    centre = df.groupby("region")[["latitude", "longitude"]].transform("median")
    lat1, lon1, lat2, lon2 = map(np.radians, [df.latitude, df.longitude, centre.latitude, centre.longitude])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    df["km_to_centre"] = 6371 * 2 * np.arcsin(np.sqrt(a))

    # --- Filtering ---------------------------------------------------------
    steps = {"raw": n_raw}
    df = df[df["price"].notna()]; steps["has price"] = len(df)
    # Listings with no reviews in the last 12 months are often stale/inactive
    df = df[df["number_of_reviews_ltm"] > 0]; steps["reviewed in last 12m"] = len(df)
    # Long-term rentals (min stay >= 30 nights) are a different market
    df = df[df["minimum_nights"] < 30]; steps["short-term (<30 night min)"] = len(df)
    # Trim extreme prices: a floor in local currency, and a per-region 99.5th percentile ceiling
    cap = df.groupby("region")["price"].transform(lambda p: p.quantile(0.995))
    df = df[(df["price"] >= cfg["min_price"]) & (df["price"] <= cap)]; steps["price outliers removed"] = len(df)

    df = df.drop(columns=["amenities", "bathrooms_text", "host_since", "last_review", "last_scraped"])
    df["log_price"] = np.log(df["price"])

    out = OUT / country
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "listings_clean.parquet", index=False)
    (out / "steps.json").write_text(json.dumps(steps))

    print(f"== {cfg['name']} ({cfg['currency']}). Rows after each step:")
    for k, v in steps.items():
        print(f"  {k:<30}{v:>8,}")
    print("Listings and median nightly price, largest regions:")
    print(df.groupby("region")["price"].agg(["count", "median"]).sort_values("count", ascending=False).head(12).round(0).to_string())


if __name__ == "__main__":
    for c in sys.argv[1:] or list(COUNTRIES):
        main(c)
