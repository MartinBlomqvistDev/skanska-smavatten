"""Checks the map of small waters against the report on its 30 sheets.

Three groups are reported apart. On the test sheets the models were never trained, and the rule
of the map was fixed before they were scored there. The former test sheets have more woodland. On
the development sheets the map uses held-out heatmaps, and the rule was chosen there.

For places without water on today's map, the report's count from the 2000s tells whether a small
water remained. The share of the report's own 2000s points that lie near water on today's map
tells how much that map leaves out.

The 1940s photographs are joined along the edges of the map sheets. The number of places near an
edge is therefore compared with what an even spread over each sheet would give.

Writes out/county_map/check.json.

Usage:
    python pipeline/30_check_county_map.py
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
import yaml

from skanska_smavatten.county_map import compare_with_report, confirmed_places, near_water, positions
from skanska_smavatten.crossval import inside_mask
from skanska_smavatten.periods import Photographs
from skanska_smavatten.sheets import sheet_polygon_sweref


def near_edges(rows: list[dict[str, str]], distance: float) -> dict[str, int]:
    """Places within a distance in metres of their sheet's edge, found and expected from an even spread."""
    found, expected = 0, 0.0
    outlines = {code: shapely.Polygon(sheet_polygon_sweref(code)) for code in {row["sheet"] for row in rows}}
    share = {code: 1 - outline.buffer(-distance).area / outline.area for code, outline in outlines.items()}
    for row in rows:
        point = shapely.Point(float(row["easting"]), float(row["northing"]))
        found += outlines[row["sheet"]].exterior.distance(point) <= distance
        expected += share[row["sheet"]]
    return {"within_m": distance, "found": int(found), "expected": round(expected)}


def main() -> None:
    """Counts the places of every sheet in the report and writes the sums."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config/county_map.yaml"))
    parser.add_argument("--places", type=Path, default=Path("out/county_map/small_waters_1940s.csv"))
    parser.add_argument("--mark", type=Path, default=Path("data/topografi10/mark/mark_ln12.gpkg"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--later", type=Path, default=Path("data/later_photos"))
    parser.add_argument("--out", type=Path, default=Path("out/county_map/check.json"))
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cfg = yaml.safe_load(Path(settings["model_config"]).read_text(encoding="utf-8"))
    split = yaml.safe_load(Path(cfg["base_config"]).read_text(encoding="utf-8"))["split"]
    later = yaml.safe_load(Path(cfg["later_photos_config"]).read_text(encoding="utf-8"))
    photographs = Photographs(args.prepared, args.later, later)
    groups = {
        "test": split["test"],
        "former_test": split["secondary_evaluation"],
        "development": [code for fold in split["development_folds"] for code in fold],
    }
    with args.places.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    def report_points(period: str, code: str) -> np.ndarray:
        data = photographs.load(period, code)
        return positions(data.points[inside_mask(data.points, data.mask)], data.transform)

    sheets, on_map_2000s, total_2000s = {}, 0, 0
    marked, matched = Counter(), Counter()
    for code in [code for codes in groups.values() for code in codes]:
        mine = [row for row in rows if row["sheet"] == code]
        places = np.array([(float(row["easting"]), float(row["northing"])) for row in mine]).reshape(-1, 2)
        on_map = np.array([row["water_on_todays_map"] == "True" for row in mine], dtype=bool)
        earlier, remaining = report_points("1940", code), report_points("2000", code)
        sheets[code] = compare_with_report(
            places, on_map, earlier, remaining, settings["match_radius_m"], settings["remains_within_m"]
        )
        kinds = [row["land_cover_today"] for row in mine]
        marked.update(kinds)
        hits = confirmed_places(places, earlier, settings["match_radius_m"]).tolist()
        matched.update(kind for kind, hit in zip(kinds, hits, strict=True) if hit)
        on_map_2000s += int(near_water(remaining, args.mark, settings["water_today_within_m"]).sum())
        total_2000s += len(remaining)
    names = list(next(iter(sheets.values())))
    sums = {group: {name: sum(sheets[code][name] for code in codes) for name in names} for group, codes in groups.items()}
    sums["all"] = {name: sum(sums[group][name] for group in groups) for name in names}
    report = {
        "groups": groups,
        "sums": sums,
        "report_2000s": {"points": total_2000s, "with_water_on_todays_map": on_map_2000s},
        "by_land_cover_today": {kind: {"places": n, "confirmed": matched[kind]} for kind, n in marked.most_common()},
        "near_sheet_edges": near_edges(rows, settings["edge_m"]),
        "sheets": sheets,
    }
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(json.dumps({name: value for name, value in report.items() if name != "sheets"}, indent=1))


if __name__ == "__main__":
    main()
