# Airbnb prices, mapped and modelled

**[Live demo](https://harshini-mitra.github.io/Airbnb/)**: a scroll-driven map of 68,595 listings, then an in-browser price estimator.

**Australia is live. More countries are coming soon.** Inside Airbnb publishes the same data for over 100 cities worldwide, so the pipeline can be extended to them.

## Australia: what drives the price?

A nightly-price model trained on about 69,000 active Airbnb listings across 11 Australian regions: Sydney, Melbourne, Brisbane, Tasmania, Western Australia and six regional and coastal areas. Data comes from [Inside Airbnb](https://insideairbnb.com/get-the-data/) (September 2026 scrape).

## Questions
1. What features drive the nightly price of an Australian Airbnb listing?
2. Given a listing's features, what is a fair price, and which listings are priced well above or below that?

## Pipeline
```bash
pip install -r requirements.txt
```
```bash
python src/clean.py   # combine and clean all regions -> data/processed/listings_clean.parquet
```
```bash
python src/train.py   # baseline vs LightGBM, SHAP -> reports/, models/
```
Raw files go in `data/raw/` as `<state>_<region>.csv.gz` (`listings.csv.gz` from Inside Airbnb).

## Cleaning decisions
| Step | Rows left |
|---|---:|
| All listings | 103,747 |
| Has a price | 87,336 |
| Reviewed in the last 12 months (drops stale listings) | 69,396 |
| Minimum stay under 30 nights (drops long-term rentals) | 68,955 |
| Price between $30 and the region's 99.5th percentile | **68,595** |

## Results (5-fold cross-validation, grouped by host)
Folds are grouped by `host_id`, so one host's near-identical listings can't appear in both the training and test folds.

| Model | MAE | Median abs. error | MAPE | R² (log price) |
|---|---:|---:|---:|---:|
| Baseline: median for the same region, room type and bedroom count | $122 | $72 | 30.5% | 0.62 |
| **LightGBM** | **$92** | **$54** | **22.6%** | **0.79** |

The model cuts the baseline's average error by about 25%. Errors are lowest in Brisbane and Melbourne (MAE $60–67) and highest in holiday regions such as Mornington Peninsula and Northern Rivers (MAE $140–170), where prices are higher and vary more.

Top price drivers (mean |SHAP|): bedrooms, neighbourhood, property type, guests accommodated, bathrooms, reviews per month, minimum nights.

## Limitations
- Prices are listed prices on the scrape date, not prices guests actually paid, and they vary by season.
- The NT and ACT are not in Inside Airbnb's coverage.
- `reviews_per_month` partly reflects demand, which is itself affected by price, so its SHAP value shows association, not cause.

## Next steps
- [ ] Exploratory notebook: maps, price by region, seasonality from `calendar.csv.gz`
- [ ] Under- and over-priced listing finder (`value_gap_pct` in `predictions.parquet`)
- [ ] Text features from listing descriptions and reviews
- [x] Browser app: scroll story and price estimator (`app/`, built by `python src/export_app.py`, deployed to GitHub Pages by `.github/workflows/pages.yml`)
