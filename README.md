# Airbnb prices, mapped and modelled

**[Live demo](https://harshini-mitra.github.io/Airbnb/)**: a scroll-driven night map of Airbnb listings in six countries, then an in-browser price estimator. Pick a country at the top of the page or in the estimator.

**Live: Australia, New Zealand, Japan, the United Kingdom, Canada and the United States.** More countries are coming. India was planned but [Inside Airbnb](https://insideairbnb.com/get-the-data/) has no Indian data yet.

## Questions
1. What drives the nightly price of an Airbnb listing, and does that differ between countries?
2. Given a listing's features, what is a fair price?

## Results (5-fold cross-validation, grouped by host)
One LightGBM model per country, each compared with a rule of thumb: the median price for listings in the same region with the same room type and bedroom count. Folds are grouped by `host_id`, so one host's near-identical listings can't appear in both the training and test folds. Errors are in each country's own currency.

| Country | Currency | Listings | Baseline MAE | Model MAE | Error cut | MAPE | R² (log price) |
|---|---|---:|---:|---:|---:|---:|---:|
| Australia | AUD | 68,595 | $122 | **$92** | **25%** | 30.5% → 22.6% | 0.62 → 0.79 |
| New Zealand | NZD | 37,999 | NZ$115 | **NZ$87** | **25%** | 31.3% → 22.9% | 0.63 → 0.80 |
| Japan | JPY | 16,709 | ¥9,961 | **¥7,167** | **28%** | 39.3% → 27.3% | 0.39 → 0.70 |
| United Kingdom | GBP | 50,555 | £67 | **£45** | **33%** | 33.2% → 22.4% | 0.62 → 0.82 |
| Canada | CAD | 27,732 | C$100 | **C$65** | **35%** | 44.6% → 23.4% | 0.45 → 0.80 |
| United States | USD | 140,314 | US$120 | **US$84** | **30%** | 36.2% → 24.2% | 0.57 → 0.80 |

The model beats the rule of thumb by 25–35% in every country. Size (bedrooms or guest count) and neighbourhood are in the top five SHAP features in every country. Canada stands out: minimum stay is its single biggest driver. Individual amenities matter much less everywhere (`reports/<country>/shap_importance.csv`).

The estimator on the page uses a lighter model per country that only takes what a visitor can type in (location, size, amenities), so it is a little less accurate than these numbers.

## Data and cleaning
Every city or region Inside Airbnb publishes for each country (scrapes from September to November 2026). Japan is Tokyo only; the US and Canada are a set of cities, not whole countries; New Zealand uses districts and wards in place of neighbourhoods.

| Country | Files | All listings | Has a price | Reviewed in last 12 months | Min stay under 30 nights | After price outliers |
|---|---:|---:|---:|---:|---:|---:|
| Australia | 11 | 103,747 | 87,336 | 69,396 | 68,955 | **68,595** |
| New Zealand | 1 | 52,655 | 47,017 | 38,263 | 38,250 | **37,999** |
| Japan | 1 | 35,970 | 33,581 | 28,421 | 16,846 | **16,709** |
| United Kingdom | 4 | 109,027 | 74,103 | 51,427 | 50,811 | **50,555** |
| Canada | 8 | 54,411 | 44,263 | 32,506 | 27,917 | **27,732** |
| United States | 35 | 284,845 | 240,921 | 164,967 | 141,043 | **140,314** |

Price outliers: below a local-currency floor (A$30, NZ$30, ¥2,500, £15, C$30, US$20) or above the region's 99.5th percentile. Japan and New York lose many listings to the 30-night rule because local laws push hosts to long stays.

## Pipeline
```bash
pip install -r requirements.txt
```
```bash
python src/download.py   # all countries in src/countries.py -> data/raw/<country>/
```
```bash
python src/clean.py      # -> data/processed/<country>/listings_clean.parquet
```
```bash
python src/train.py      # baseline vs LightGBM, SHAP -> reports/<country>/, models/<country>/
```
```bash
python src/export_app.py # browser models and map data -> app/data/<country>/
```
Each script takes country names to run just those, e.g. `python src/train.py japan canada`. To add a country, give it an entry in `src/countries.py` (currency, price floor, hero zoom views) and run the four steps.

## The page
`app/` is a static site (deployed to GitHub Pages by `.github/workflows/pages.yml`). The models run in the browser: `app/predict.js` walks the exported LightGBM trees, and matches Python's predictions to within 0.00002 on the log scale. Large countries show a random sample of up to 70,000 listings on the map; the models use all of them.

## Limitations
- Prices are listed prices on the scrape date, not prices guests actually paid, and they vary by season.
- Currencies are not converted, so compare countries by percentage error, not by the raw numbers.
- `reviews_per_month` partly reflects demand, which is itself affected by price, so its SHAP value shows association, not cause.

## Next steps
- [ ] More countries (Inside Airbnb also covers much of Europe, Latin America and parts of Asia)
- [ ] Seasonality from `calendar.csv.gz`
- [ ] Under- and over-priced listing finder (`value_gap_pct` in `data/processed/<country>/predictions.parquet`)
- [ ] Text features from listing descriptions and reviews
