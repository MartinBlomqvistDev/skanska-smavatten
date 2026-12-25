"""Writes the data files of the map page in site/.

- site/places.json: the places of results/small_waters_1940s.csv as [longitude, latitude, water],
  where water is 1 if today's map shows water within 50 m and 0 otherwise;
- site/names.json: towns, villages and farms in Skåne from Topografi 10's text layer, as
  [name, latitude, longitude, nearest town, size]. The page fetches it when a search starts.

Both are WGS 84 and kept small, so that the page opens fast on a phone.

Usage:
    python pipeline/32_build_map_page.py
"""

import argparse
import csv
import json
from pathlib import Path

from skanska_smavatten.geo import SWEREF99TM, transform
from skanska_smavatten.place_names import merge_labels, nearest_town, read_labels

WGS84 = "EPSG:4326"


def write_json(path: Path, value: object) -> None:
    """Writes compact UTF-8 JSON and prints its size."""
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")), encoding="utf-8", newline="\n")
    print(f"{path.as_posix()}: {path.stat().st_size / 1000:.0f} kB")


def main() -> None:
    """Reads the map and the text layer and writes the two files."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--places", type=Path, default=Path("results/small_waters_1940s.csv"))
    parser.add_argument("--text", type=Path, default=Path("data/topografi10/text/text_ln12.gpkg"))
    parser.add_argument("--site", type=Path, default=Path("site"))
    args = parser.parse_args()

    places = []
    with args.places.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            lon, lat = transform(float(row["easting"]), float(row["northing"]), SWEREF99TM, WGS84)
            places.append([round(lon, 5), round(lat, 5), int(row["water_on_todays_map"] == "True")])
    write_json(args.site / "places.json", places)

    names = merge_labels(read_labels(args.text))
    rows = []
    for place, near in zip(names, nearest_town(names), strict=True):
        lon, lat = transform(place.easting, place.northing, SWEREF99TM, WGS84)
        rows.append([place.name, round(lat, 4), round(lon, 4), near, place.size])
    write_json(args.site / "names.json", rows)
    print(f"{len(places)} places, {len(rows)} names")


if __name__ == "__main__":
    main()
