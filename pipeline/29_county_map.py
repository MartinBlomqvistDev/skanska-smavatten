"""Puts the places found by pipeline/28_search_county.py together as one map of Skåne.

Places outside Skåne or in the sea are left out, and a water found on two neighbouring sheets is
kept once. Each place gets today's land cover class and whether today's map (Topografi 10) shows
water within 50 m. A small water can exist today without being on that map.

Writes out/county_map/small_waters_1940s.geojson in WGS 84, small_waters_1940s.csv with SWEREF 99
TM coordinates, and summary.json.

Usage:
    python pipeline/29_county_map.py
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from skanska_smavatten.county_map import classes_at, near_water, read_sheets, without_repeats
from skanska_smavatten.geo import SWEREF99TM, WGS84, transform


def main() -> None:
    """Writes the map in two formats and a summary."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config/county_map.yaml"))
    parser.add_argument("--mark", type=Path, default=Path("data/topografi10/mark/mark_ln12.gpkg"))
    parser.add_argument("--out", type=Path, default=Path("out/county_map"))
    parser.add_argument("--allow-missing", action="store_true", help="make a map of the sheets searched so far")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    land = read_sheets(Path(cfg["sheets"]))
    paths = {code: args.out / "sheets" / f"{code}.json" for code in land}
    missing = [code for code, path in paths.items() if not path.exists()]
    if missing and not args.allow_missing:
        raise SystemExit(f"{len(missing)} sheets are not searched: {missing[:10]}")
    sheets = [json.loads(path.read_text(encoding="utf-8")) for path in paths.values() if path.exists()]
    rows = [(s["sheet"], p["easting"], p["northing"], p["score"]) for s in sheets for p in s["places"]]
    places = np.array([row[1:3] for row in rows], dtype=float).reshape(-1, 2)
    kinds = classes_at(places, args.mark)
    inside = np.array([kind is not None and kind != "Hav" for kind in kinds], dtype=bool)
    keep = np.zeros(len(rows), dtype=bool)
    keep[inside] = without_repeats(places[inside], np.array([row[3] for row in rows])[inside], cfg["min_distance_m"])
    kept = np.flatnonzero(keep)
    water = near_water(places[kept], args.mark, cfg["water_today_within_m"])

    features, table = [], []
    for i, on_map in zip(kept.tolist(), water.tolist(), strict=True):
        code, east, north, score = rows[i]
        longitude, latitude = transform(east, north, SWEREF99TM, WGS84)
        properties = {"sheet": code, "score": score, "land_cover_today": kinds[i], "water_on_todays_map": on_map}
        geometry = {"type": "Point", "coordinates": [round(longitude, 6), round(latitude, 6)]}
        features.append({"type": "Feature", "geometry": geometry, "properties": properties})
        table.append({"easting": round(east, 1), "northing": round(north, 1)} | properties)
    text = json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False)
    (args.out / "small_waters_1940s.geojson").write_text(text, encoding="utf-8", newline="\n")
    with (args.out / "small_waters_1940s.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, ["easting", "northing", "sheet", "score", "land_cover_today", "water_on_todays_map"], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(table)
    photographed = sum(land[s["sheet"]] * s["photographed_share"] for s in sheets)
    summary = {
        "sheets_searched": len(sheets),
        "sheets_missing": missing,
        "land_km2": round(sum(land[s["sheet"]] for s in sheets)),
        "land_photographed_km2_approximately": round(photographed),
        "places": len(kept),
        "without_water_on_todays_map": int((~water).sum()),
        "left_out": {"outside_skane_or_in_the_sea": int((~inside).sum()), "found_twice": int(inside.sum()) - len(kept)},
        "land_cover_today": dict(Counter(kinds[i] for i in kept.tolist()).most_common()),
        "places_per_sheet": dict(Counter(rows[i][0] for i in kept.tolist()).most_common()),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    print({name: value for name, value in summary.items() if name != "places_per_sheet"})


if __name__ == "__main__":
    main()
