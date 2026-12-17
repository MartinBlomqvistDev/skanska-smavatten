"""Gating check for variant B: does the relief band put vanished small waters lower than random points?

Run before variant B is trained, on the development sheets only (docs/model_protocol_v2.md,
"Gating check for variant B"). A 1940s point has vanished when it does not survive by
crossval.sheet_survival: the report has no 2000s point within survival_radius_m of it, both
epochs compared as printed. The flags follow the order of the prepared points in
data/prepared/<sheet>.npz, which carry the sheet's own offset, and sheet_survival checks that
the two line up. Vanished points outside the sheet mask, by crossval.inside_mask, are left
out, as in model selection.

Each sheet gets as many random points as it has vanished points, drawn without replacement
from the pixels inside its mask where the relief band is valid. One numpy generator, seeded
with gating_check.random_seed, draws for the sheets in configuration order. Every point takes
the lowest relief within gating_check.point_window_m of it; a vanished point without valid
relief that close is left out before the random points are drawn.

The AUC is the probability that a vanished point lies lower than a random point, ties counted
as one half (Mann-Whitney), pooled over all development sheets. Variant B is trained only if it
is at least gating_check.min_auc. The AUC is written and printed unrounded, so a value just
below the threshold never shows as reaching it. The AUC of each sheet is written as a
description and decides nothing.

Needs data/relief/ from pipeline/10_relief.py. Writes out/model2/gating_check.json.

Usage:
    python pipeline/11_gating_check.py --config config/model_v2.yaml
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from skanska_smavatten.crossval import inside_mask, sheet_survival
from skanska_smavatten.evaluation import mann_whitney_auc
from skanska_smavatten.relief import load_relief, lowest_within
from skanska_smavatten.sheets import load_sheet, split_sheets


def main() -> None:
    """Samples the relief band at vanished and random points, scores the AUC and writes the result."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config/model_v2.yaml"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--relief", type=Path, default=Path("data/relief"))
    parser.add_argument("--points", type=Path, default=Path("data/reference/report2005_points.csv"))
    parser.add_argument("--out", type=Path, default=Path("out/model2/gating_check.json"))
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    gate = cfg["gating_check"]
    rng = np.random.default_rng(gate["random_seed"])

    low_vanished, low_random, per_sheet = [], [], {}
    for sheet in split_sheets(args.config, ("development_folds",)):
        s = load_sheet(args.prepared / f"{sheet}.npz")
        band = load_relief(args.relief / f"{sheet}.npz")
        if band.relief.shape != s.image.shape or band.transform != s.transform:
            raise SystemExit(f"{sheet}: the relief band is not on the sheet's grid")
        try:
            gone = ~sheet_survival(args.points, s, cfg["survival_radius_m"])
        except ValueError as err:
            raise SystemExit(str(err)) from err
        in_mask = inside_mask(s.points, s.mask)
        radius_px = gate["point_window_m"] / s.transform.a
        v = lowest_within(band.relief, band.valid, s.points[gone & in_mask], radius_px)
        v = v[~np.isnan(v)]
        pick = rng.choice(np.flatnonzero(s.mask & band.valid), size=len(v), replace=False)
        rand = np.stack(np.unravel_index(pick, s.mask.shape), axis=1).astype(float)
        r = lowest_within(band.relief, band.valid, rand, radius_px)
        low_vanished.append(v)
        low_random.append(r)
        per_sheet[sheet] = {
            "points_1940": len(s.points),
            "vanished": int(gone.sum()),
            "vanished_outside_mask": int((gone & ~in_mask).sum()),
            "vanished_without_relief": int((gone & in_mask).sum()) - len(v),
            "vanished_used": len(v),
            "random_points": len(r),
            "auc": mann_whitney_auc(-v, -r) if len(v) else None,
        }
        print(sheet, json.dumps(per_sheet[sheet]), flush=True)

    v, r = np.concatenate(low_vanished), np.concatenate(low_random)
    auc = mann_whitney_auc(-v, -r)  # a lower relief scores higher, so a vanished point lower counts
    points_1940 = sum(x["points_1940"] for x in per_sheet.values())
    result = {
        "protocol": "docs/model_protocol_v2.md, Gating check for variant B",
        "sheets": list(per_sheet),
        "survival_radius_m": cfg["survival_radius_m"],
        "point_window_m": gate["point_window_m"],
        "random_seed": gate["random_seed"],
        "min_auc": gate["min_auc"],
        "points_1940": points_1940,
        "surviving_share": round(1 - sum(x["vanished"] for x in per_sheet.values()) / points_1940, 4),
        "vanished_points": len(v),
        "random_points": len(r),
        "median_lowest_relief_m": {"vanished": round(float(np.median(v)), 3), "random": round(float(np.median(r)), 3)},
        "auc": auc,
        "passed": bool(auc >= gate["min_auc"]),
        "per_sheet": per_sheet,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    verdict = "passes: train variant B" if result["passed"] else "fails: variant B is dropped"
    print(f"AUC {auc!r} over {len(v)} vanished and {len(r)} random points; {verdict} (min {gate['min_auc']})")


if __name__ == "__main__":
    main()
