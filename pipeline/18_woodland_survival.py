"""Counts, by today's forest, the report's small waters that survive to the 2000s and those that are new.

A band from today's terrain model shows small waters that still exist and the hollows that
others left. Two shares from the report's own points, per forest class, tell how far the waters
of the 2000s overlap the 1940s count:

- of the 1940s points, the share with a 2000s point within the survival radius (surviving);
- of the 2000s points, the share with no 1940s point within the survival radius (new).

In the report's figure the 2000s points lie a little to the side of the 1940s points for the same
water. The step measures that displacement as the median over the pairs of points, one from each
epoch, that are each other's nearest within the survival radius. It moves the 2000s points back
by it before anything is counted. The counts without the correction are written too: that is how
the cross-validation measures survival.

Some 1940s points have a 2000s point nearby by chance. The step estimates how many by moving each
sheet's 2000s points 150, 250 and 400 m in eight directions and counting again.

The report counted the 2000s in orthophotos taken from May to September. A small water hidden
under trees may still be there without a point, so the surviving share may be too low in woodland.
The report also says that small waters are easier to find in the 2000s photographs than in those
of the 1940s, so a new one may have been missed in the 1940s.

The forest class of a point is the forest share within 30 m of it today, from Topografi 10's mark
layer, as in the visibility check (docs/visibility_protocol.md). Every point is placed on the
sheet with the offset its 1940s points were prepared with.

Writes out/survival/woodland_survival.json with the counts per sheet and the shares per forest
class, each with a Wilson 95 % interval, and prints the table.

Usage:
    python pipeline/18_woodland_survival.py --config config/visibility.yaml
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import cKDTree

from skanska_smavatten.crossval import inside_mask, surviving_mask
from skanska_smavatten.landcover import burn, forest_polygons, raster_bounds
from skanska_smavatten.reference import load_points
from skanska_smavatten.sheets import SheetData, load_sheet, world_to_pixels
from skanska_smavatten.visibility import FOREST_CLASSES, disc_share, forest_class, share_by_class

CHANCE_SHIFTS_M = [
    (distance * np.sin(angle), distance * np.cos(angle))
    for distance in (150, 250, 400)
    for angle in np.arange(8) * np.pi / 4
]


def displacement(pairs: list[tuple[np.ndarray, np.ndarray]], radius_m: float) -> tuple[np.ndarray, int]:
    """How far the 2000s points lie from the 1940s points for the same water, east and north in metres.

    Args:
        pairs: For each sheet, its printed 1940s points and its printed 2000s points.
        radius_m: Largest distance between two points that are taken as the same water.

    Returns:
        The median of 2000s minus 1940s over the points that are each other's nearest within
        radius_m, and the number of such pairs.
    """
    steps = []
    for old, new in pairs:
        if len(old) == 0 or len(new) == 0:
            continue
        distance, nearest_new = cKDTree(new).query(old)
        _, nearest_old = cKDTree(old).query(new)
        mutual = (nearest_old[nearest_new] == np.arange(len(old))) & (distance <= radius_m)
        steps.append(new[nearest_new[mutual]] - old[mutual])
    steps = np.concatenate(steps)
    return np.median(steps, axis=0), len(steps)


def classes_at(pixels: np.ndarray, forest: np.ndarray, rules: dict) -> list[str]:
    """The forest class at each (row, col) point, from today's forest share around its pixel."""
    return [
        forest_class(
            disc_share(forest, int(r), int(c), rules["forest_radius_m"]), rules["open_below"], rules["woodland_from"]
        )
        for r, c in pixels.round().astype(int)
    ]


def sheet_points(
    data: SheetData, forest: np.ndarray, old: np.ndarray, new: np.ndarray, rules: dict, radius_m: float
) -> dict[str, tuple[list[str], np.ndarray]]:
    """The forest class and flag of each report point of one sheet inside its mask, per epoch.

    Args:
        data: The prepared sheet, for its offset, transform and mask.
        forest: Today's forest on its grid.
        old: The sheet's 1940s points as printed, easting and northing.
        new: Its 2000s points in the same coordinates.
        rules: config/visibility.yaml, for the forest radius and class limits.
        radius_m: Survival radius.

    Returns:
        {"1940": (classes, surviving), "2000": (classes, new)}: surviving marks a 1940s point
        with a 2000s point within radius_m, new a 2000s point with no 1940s point within it.
    """
    out = {}
    for epoch, points, flags in (
        ("1940", old, surviving_mask(old, new, radius_m)),
        ("2000", new, ~surviving_mask(new, old, radius_m)),
    ):
        pixels = world_to_pixels(points + np.array(data.offset_m), data.transform)
        inside = inside_mask(pixels, data.mask)
        out[epoch] = (classes_at(pixels[inside], forest, rules), flags[inside])
    return out


def chance_neighbours(old: np.ndarray, new: np.ndarray, inside: np.ndarray, radius_m: float) -> np.ndarray:
    """The share of CHANCE_SHIFTS_M at which each 1940s point inside the mask has a 2000s point within radius_m."""
    return np.mean([surviving_mask(old, new + np.array(shift), radius_m)[inside] for shift in CHANCE_SHIFTS_M], axis=0)


def main() -> None:
    """Counts the points per sheet and forest class and writes the shares."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config/visibility.yaml"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--points", type=Path, default=Path("data/reference/report2005_points.csv"))
    parser.add_argument("--gpkg", type=Path, default=Path("data/topografi10/mark/mark_ln12.gpkg"))
    parser.add_argument("--out", type=Path, default=Path("out/survival/woodland_survival.json"))
    args = parser.parse_args()
    if not args.gpkg.exists():
        parser.error(f"{args.gpkg} is missing; it is the mark layer of Topografi 10 Nedladdning, vektor")
    rules = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    protocol = yaml.safe_load(Path(rules["protocol_config"]).read_text(encoding="utf-8"))
    radius = protocol["survival_radius_m"]
    codes = [code for fold in protocol["split"]["development_folds"] for code in fold]

    printed = {
        code: tuple(load_points(args.points, code, epoch, apply_offset=False) for epoch in ("1940", "2000"))
        for code in codes
    }
    shift, pairs = displacement(list(printed.values()), radius)
    print(f"2000s points lie {shift[0]:.1f} m east, {shift[1]:.1f} m north of the 1940s points ({pairs} pairs)")

    counted = {name: {"1940": ([], []), "2000": ([], [])} for name in ("corrected", "as_printed")}
    chance, per_sheet = [], {}
    for code in codes:
        data = load_sheet(args.prepared / f"{code}.npz")
        forest = burn(forest_polygons(args.gpkg, raster_bounds(data)), data)
        old, new = printed[code]
        for name, moved in (("corrected", new - shift), ("as_printed", new)):
            for epoch, (classes, flags) in sheet_points(data, forest, old, moved, rules, radius).items():
                counted[name][epoch][0].extend(classes)
                counted[name][epoch][1].extend(flags)
                if name == "corrected":
                    per_sheet.setdefault(code, {})[epoch] = {
                        key: [e["points"], e["flagged"]] for key, e in share_by_class(classes, flags).items()
                    }
        pixels = world_to_pixels(old + np.array(data.offset_m), data.transform)
        chance.extend(chance_neighbours(old, new - shift, inside_mask(pixels, data.mask), radius))
        counts = [per_sheet[code][epoch]["all"][0] for epoch in ("1940", "2000")]
        print(f"{code}: {counts[0]} points of the 1940s, {counts[1]} of the 2000s", flush=True)

    shares = {
        name: {epoch: share_by_class(classes, np.array(flags)) for epoch, (classes, flags) in epochs.items()}
        for name, epochs in counted.items()
    }
    classes, chance = np.array(counted["corrected"]["1940"][0]), np.array(chance)
    by_chance = {name: float(chance[classes == name].sum()) for name in FOREST_CLASSES} | {"all": float(chance.sum())}
    summary = {
        "survival_radius_m": radius,
        "forest_radius_m": rules["forest_radius_m"],
        "open_below": rules["open_below"],
        "woodland_from": rules["woodland_from"],
        "sheets": codes,
        "displacement_m": {"east": float(shift[0]), "north": float(shift[1]), "pairs": pairs},
        "surviving_1940": shares["corrected"]["1940"],
        "surviving_by_chance": by_chance,
        "new_2000": shares["corrected"]["2000"],
        "as_printed": {"surviving_1940": shares["as_printed"]["1940"], "new_2000": shares["as_printed"]["2000"]},
        "per_sheet": per_sheet,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(summary, indent=2) + "\n").encode("utf-8"))

    for title, name in (("corrected", "corrected"), ("as printed", "as_printed")):
        print(f"\n{title:<10} {'1940s points':>12} {'surviving':>24} {'by chance':>10} {'2000s points':>13} {'new':>24}")
        for key in (*FOREST_CLASSES, "all"):
            old, new = shares[name]["1940"][key], shares[name]["2000"][key]
            expected = f"{by_chance[key]:.1f}" if name == "corrected" else ""
            print(f"{key:<10} {old['points']:>12} {_share(old):>24} {expected:>10} {new['points']:>13} {_share(new):>24}")
    print(f"\nwrote {args.out}")


def _share(entry: dict) -> str:
    """The count, the share and its interval, as printed in the table."""
    if entry["share"] is None:
        return "-"
    return f"{entry['flagged']}, {entry['share']:.0%} ({entry['low']:.0%}-{entry['high']:.0%})"


if __name__ == "__main__":
    main()
