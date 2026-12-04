"""Download the latest Inside Airbnb listings for every Australian region.

Usage: python src/download.py
Writes data/raw/<state>_<region>.csv.gz
"""
from pathlib import Path
import re
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PAGE = "https://insideairbnb.com/get-the-data/"
PATTERN = r"https://data\.insideairbnb\.com/australia/([a-z]+)/([a-z-]+)/[\d-]+/data/listings\.csv\.gz"


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    html = urllib.request.urlopen(PAGE).read().decode("utf-8", "ignore")
    urls = sorted(set(m.group(0) for m in re.finditer(PATTERN, html)))
    if not urls:
        raise SystemExit("No Australian listings found on the Inside Airbnb page.")
    for url in urls:
        state, region = re.match(PATTERN, url).groups()
        dest = RAW / f"{state}_{region}.csv.gz"
        print(f"Downloading {state}/{region} ...")
        urllib.request.urlretrieve(url, dest)
    print(f"Done: {len(urls)} regions in {RAW}")


if __name__ == "__main__":
    main()
