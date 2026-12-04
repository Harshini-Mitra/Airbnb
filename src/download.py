"""Download the latest Inside Airbnb listings for one country, or all configured countries.

Usage: python src/download.py [country ...]      e.g. python src/download.py japan canada
Writes data/raw/<country>/<state>_<region>.csv.gz (one file per city or region)
"""
from pathlib import Path
import re
import sys
import urllib.parse
import urllib.request

from countries import COUNTRIES

ROOT = Path(__file__).resolve().parents[1]
PAGE = "https://insideairbnb.com/get-the-data/"


def file_name(path_parts: list) -> str:
    # e.g. ['united-states', 'ny', 'new-york-city'] -> ny_new-york-city; ['new-zealand'] -> new-zealand
    parts = path_parts[1:] or path_parts
    if len(parts) >= 2:
        return f"{parts[-2]}_{parts[-1]}"
    return parts[-1]


def main(countries: list) -> None:
    html = urllib.request.urlopen(PAGE).read().decode("utf-8", "ignore")
    urls = sorted(set(re.findall(r"https://data\.insideairbnb\.com/[^\"']+?/data/listings\.csv\.gz", html)))
    for c in countries:
        cfg = COUNTRIES[c]
        mine = [u for u in urls if u.split("/")[3] == cfg["path"]]
        if not mine:
            print(f"{c}: not on Inside Airbnb, skipped")
            continue
        out = ROOT / "data" / "raw" / c
        out.mkdir(parents=True, exist_ok=True)
        for u in mine:
            parts = u.split("/")[3:-3]  # country/.../region (drops the date, 'data', file name)
            dest = out / f"{file_name(parts).replace('ō', 'o')}.csv.gz"
            if dest.exists():
                continue
            print(f"{c}: downloading {'/'.join(parts)}")
            urllib.request.urlretrieve(urllib.parse.quote(u, safe=':/'), dest)
        print(f"{c}: {len(mine)} files in {out}")


if __name__ == "__main__":
    main(sys.argv[1:] or list(COUNTRIES))
