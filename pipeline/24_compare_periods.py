"""Compares models A and C over the 23 development sheets and applies protocol 3's rules.

Model A was trained on the 1940s photographs alone (pipeline/06_train.py), model C on
photographs from the 1940s, 1985 and 1998 to 2002 (pipeline/22_train_periods.py). Both are
scored on held-out sheets only, with three training seeds each (docs/model_protocol_v3.md,
config/model_v3.yaml):

- one threshold per model and seed, from the 1940s and the 2000s photographs together;
- the two conditions for selecting C, the difference between the models in each period with an
  interval over drawn sheets, and recall by survival and by today's forest;
- the change since the 1940s: the AUC between remaining and vanished 1940s points, the ratio of
  recall, the change in the count beside what the training folds alone give, and the correlation
  of the change per sheet with the report's.

The step first recomputes model A's macro F1. It stops if the limits in the configuration do not
follow from it. A's heatmaps of the 1985 photographs exist for one seed; the step predicts them
for the other two. With --check-a the step ends after model A.

Writes out/model3/comparison.json and prints a summary.

Usage:
    python pipeline/24_compare_periods.py
    python pipeline/24_compare_periods.py --check-a
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import yaml

from skanska_smavatten.comparison import (
    change_from_training_folds,
    follows_change,
    log_change,
    model_results,
    period_counts,
    period_runs,
    select_c,
    selection_margin,
)
from skanska_smavatten.crossval import TOLERANCE, inside_mask, out_of_fold_heatmaps, peaks_by_threshold, surviving_mask
from skanska_smavatten.heldout import report_counts
from skanska_smavatten.landcover import burn, forest_polygons, raster_bounds
from skanska_smavatten.later_scoring import (
    auc_terms,
    draw_sheets,
    estimate,
    expected_counts,
    f1_from_counts,
    highest_within,
)
from skanska_smavatten.model import UNet, match_pairs, predict_sheet
from skanska_smavatten.periods import Photographs
from skanska_smavatten.reference import load_points
from skanska_smavatten.sheets import world_to_pixels
from skanska_smavatten.visibility import disc_share, forest_class

SMALLEST_MARGIN = 0.02  # the rule in config/seed_spread.yaml, also C's largest allowed loss in the 1940s
Heatmaps = dict[tuple[str, int, str], dict[str, Path]]  # by model, seed and period: one file per sheet


def heatmaps_a(cfg: dict, base: dict, photographs: Photographs, codes: list[str], args: argparse.Namespace) -> Heatmaps:
    """Model A's held-out heatmaps for every seed and period, predicted where none is stored."""
    found: Heatmaps = {}
    fold = {code: k for k, held_out in enumerate(base["split"]["development_folds"], start=1) for code in held_out}
    for seed in cfg["seeds"]:
        run_root = args.model_a if seed == base["seed"] else args.model_a / "seeds" / str(seed)
        found["A", seed, "1940"], runs = out_of_fold_heatmaps(run_root / "A", base | {"seed": seed})
        if not runs or any(set(run["train_sheets"]) & set(run["held_out_sheets"]) for run in runs):
            raise SystemExit(f"{(run_root / 'A').as_posix()} has no finished fold, or one trained on its held-out sheets")
        for period in ("1980", "2000"):
            paths = found["A", seed, period] = {}
            for code in photographs.sheets(period, codes):
                stored = args.later_heat / period / str(seed) / f"{code}.npz"
                own = args.out / "A" / str(seed) / "heat" / period / f"{code}.npz"
                if not stored.exists() and not own.exists():
                    model = UNet(base["base_width"])
                    weights = run_root / "A" / f"fold{fold[code]}" / "model.pt"
                    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
                    heat = predict_sheet(model.eval(), photographs.load(period, code)).astype(np.float16)
                    own.parent.mkdir(parents=True, exist_ok=True)
                    partial = own.with_name(f"{code}.partial.npz")
                    np.savez_compressed(partial, heat=heat, device="cpu")
                    partial.replace(own)
                    print(f"predicted {own.as_posix()}", flush=True)
                paths[code] = stored if stored.exists() else own
    return found


def heatmaps_c(cfg: dict, base: dict, photographs: Photographs, codes: list[str], args: argparse.Namespace) -> Heatmaps:
    """Model C's held-out heatmaps for every seed and period, from its finished folds."""
    found: Heatmaps = {}
    periods = cfg["models"]["C"]["periods"]
    for seed in cfg["seeds"]:
        for run in period_runs(args.out / "C", base, seed, periods):
            for period in periods:
                paths = found.setdefault(("C", seed, period), {})
                for code in run["held_out_photographs"][period]:
                    paths[code] = args.out / "C" / str(seed) / f"fold{run['fold']}" / "heat" / period / f"{code}.npz"
                    if not paths[code].exists():
                        raise SystemExit(f"{paths[code].as_posix()} is missing")
        for period in periods:
            if sorted(found["C", seed, period]) != sorted(photographs.sheets(period, codes)):
                raise SystemExit(f"seed {seed} of C does not cover the {period}s photographs")
    return found


def score_one_sheet(code: str, heatmaps: Heatmaps, photographs: Photographs, base: dict, args: argparse.Namespace) -> dict:
    """Scores every model, seed and period on one sheet.

    The report's points of a period are matched in that period's photograph, and their forest
    class is read at the same positions. For survival and for the AUC, the points are placed on
    today's map with the shift measured for each period, as in the test on later photographs.

    Args:
        code: Economic map sheet code.
        heatmaps: Files of the held-out heatmaps.
        photographs: The prepared photographs.
        base: The configuration of protocol 2, with thresholds and distances.
        args: Paths of the report's points and of the land cover layer.

    Returns:
        surviving: which 1940s points inside the mask have a 2000s point nearby; forest: per
        period, the forest class of each point inside the mask; scored: per model, seed and
        period, the detections per threshold and which points are matched at each; auc: per model
        and seed, the sheet's terms of the AUC in the 2000s and in the 1940s photograph.
    """
    settings, radius, thresholds = photographs.settings, base["match_radius_m"], sorted(base["thresholds"])
    classes = yaml.safe_load(Path(settings["forest_classes"]).read_text(encoding="utf-8"))
    mine = {key: paths[code] for key, paths in heatmaps.items() if code in paths}
    sheets = {period: photographs.load(period, code) for period in sorted({key[2] for key in mine})}
    old, later = sheets["1940"], sheets["2000"]
    on_map = burn(forest_polygons(args.land_cover, raster_bounds(old)), old)

    def on_todays_map(period: str) -> np.ndarray:
        """The report's points of a period in metres, shifted to today's map."""
        printed = load_points(args.points, code, period, apply_offset=False)
        return printed + np.array(settings["print_offset_m"][period])

    def forest_classes(pixels: np.ndarray) -> np.ndarray:
        """Today's forest class at pixel positions; the photographs of a sheet share one grid."""
        shares = [disc_share(on_map, r, c, classes["forest_radius_m"]) for r, c in pixels.round().astype(int).tolist()]
        return np.array([forest_class(s, classes["open_below"], classes["woodland_from"]) for s in shares], dtype="U8")

    if any(data.transform != old.transform or data.mask.shape != old.mask.shape for data in sheets.values()):
        raise ValueError(f"the photographs of {code} do not share one grid")
    inside = {period: inside_mask(data.points, data.mask) for period, data in sheets.items()}
    points_1940, points_2000 = on_todays_map("1940"), on_todays_map("2000")
    on_later = world_to_pixels(points_1940, later.transform)
    both = inside["1940"] & inside_mask(on_later, later.mask)
    survives = surviving_mask(points_1940, points_2000, settings["survival_radius_m"])
    forest_both = forest_classes(world_to_pixels(points_1940[both], old.transform))

    scored, auc = {}, {}
    for (model, seed, period), path in mine.items():
        data = sheets[period]
        heat = np.load(path)["heat"].astype(np.float32)
        if heat.shape != data.mask.shape:
            raise ValueError(f"{path} has shape {heat.shape}, the photograph {data.mask.shape}")
        references = data.points[inside[period]]
        peaks = peaks_by_threshold(heat, data.mask, thresholds, int(base["min_peak_distance_m"]))
        matched = np.zeros((len(thresholds), len(references)), bool)
        for i, t in enumerate(thresholds):
            matched[i, match_pairs(peaks[t], references, radius)[1]] = True
        scored[model, seed, period] = (np.array([len(peaks[t]) for t in thresholds]), matched)
        if period in ("1940", "2000"):
            at = old.points[both] if period == "1940" else on_later[both]
            values = highest_within(heat, at, settings["score_radius_m"])
            auc.setdefault((model, seed), {})[period] = auc_terms(values, survives[both], forest_both)
    return {
        "surviving": survives[inside["1940"]],
        "forest": {period: forest_classes(data.points[inside[period]]) for period, data in sheets.items()},
        "scored": scored,
        "auc": auc,
    }


def check_limits(result: dict, rule: dict) -> None:
    """Stops unless the limits for selecting C follow from model A's recomputed macro F1."""
    first, later = result["periods"]["1940"], result["periods"]["2000"]
    margin = selection_margin(list(later["macro_f1_per_seed"].values()), SMALLEST_MARGIN)
    limits = {
        "min_macro_f1_2000_above": later["macro_f1"] + margin,
        "min_macro_f1_1940": first["macro_f1"] - SMALLEST_MARGIN,
    }
    for name, value in limits.items():
        if round(value, 4) != rule[name]:
            raise SystemExit(f"model A gives {name} {value:.4f}; the configuration has {rule[name]}")
    print(f"model A: macro F1 {first['macro_f1']:.4f} in the 1940s and {later['macro_f1']:.4f} in the 2000s photographs")
    print("the limits in the configuration follow from it", flush=True)


def show(name: str, result: dict) -> None:
    """Prints one model's main results."""
    print(f"\nModel {name}, thresholds {result['thresholds']}")
    for period, p in result["periods"].items():
        seeds = ", ".join(f"{v:.3f}" for v in p["macro_f1_per_seed"].values())
        print(
            f"  {period}s: macro F1 {p['macro_f1']:.4f} ({seeds}), precision {p['precision']:.3f}, recall {p['recall']:.3f}"
        )
        for group in [k for k in p if k.startswith("recall_")]:
            print(f"    {group}: {json.dumps(p[group])}")
    for measure, value in result["change_since_1940s"].items():
        if measure != "log_change_per_sheet":
            print(f"  {measure}: {json.dumps(value)}")


def main() -> None:
    """Scores the models, applies the rules and writes comparison.json."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config/model_v3.yaml"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--later", type=Path, default=Path("data/later_photos"))
    parser.add_argument("--points", type=Path, default=Path("data/reference/report2005_points.csv"))
    parser.add_argument("--table", type=Path, default=Path("config/reference_a3.csv"))
    parser.add_argument("--land-cover", type=Path, default=Path("data/topografi10/mark/mark_ln12.gpkg"))
    parser.add_argument("--model-a", type=Path, default=Path("out/model2"), help="model A's runs")
    parser.add_argument("--later-heat", type=Path, default=Path("out/later/heat"), help="A's heatmaps from step 21")
    parser.add_argument("--out", type=Path, default=Path("out/model3"))
    parser.add_argument("--workers", type=int, default=6, help="sheets scored at the same time")
    parser.add_argument("--check-a", action="store_true", help="only recompute model A and check the limits")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base = yaml.safe_load(Path(cfg["base_config"]).read_text(encoding="utf-8"))
    settings = yaml.safe_load(Path(cfg["later_photos_config"]).read_text(encoding="utf-8"))
    photographs = Photographs(args.prepared, args.later, settings)
    folds = base["split"]["development_folds"]
    codes = [code for held_out in folds for code in held_out]
    fold = np.array([k for k, held_out in enumerate(folds) for _ in held_out])

    heatmaps = heatmaps_a(cfg, base, photographs, codes, args)
    if not args.check_a:
        heatmaps |= heatmaps_c(cfg, base, photographs, codes, args)
    n = len(codes)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(score_one_sheet, codes, [heatmaps] * n, [photographs] * n, [base] * n, [args] * n))
    boot = cfg["bootstrap"]
    draws = draw_sheets(n, boot["samples"], boot["seed"])
    a, f1_a = model_results("A", rows, cfg, base, draws)
    show("A", a)
    check_limits(a, cfg["select_c_if"])
    if args.check_a:
        return
    c, f1_c = model_results("C", rows, cfg, base, draws)
    show("C", c)

    selection = select_c(c["periods"]["2000"]["macro_f1"], c["periods"]["1940"]["macro_f1"], cfg["select_c_if"])
    selected = all(condition.holds for condition in selection)
    difference = {}
    for period in ("1940", "1980", "2000"):
        gain = f1_c[period] - f1_a[period]
        drawn = draws if len(gain) == n else draw_sheets(len(gain), boot["samples"], boot["seed"])
        difference[period] = estimate(lambda i, gain=gain: gain[i].mean(1), drawn, boot["interval"]).model_dump()
        difference[period] |= {"sheets": len(gain), "sheets_where_c_is_higher": int((gain > TOLERANCE).sum())}

    first = {p: period_counts(rows, "A", base["seed"], p) for p in ("1940", "2000")}
    own = sorted(base["thresholds"]).index(a["thresholds"][str(base["seed"])])
    table = np.array([report_counts(args.table, "2000")[code] for code in codes], float)
    expected = {}
    for name, factor in (("unadjusted", 1.0), ("adjusted", settings["expected"]["recall_factor"]["2000"])):
        d, r, m = first["1940"].detections[:, own], first["1940"].references, first["1940"].matched[:, own]
        hits, found = expected_counts(d, r, m, table, factor)
        expected[name] = float(f1_from_counts(found, table, hits).mean())
    change = c["change_since_1940s"]
    follows = follows_change(
        change["auc_2000"]["low"],
        change["auc_2000_minus_1940"]["low"],
        change["recall_ratio_2000_to_1940"],
        cfg["follows_change_if"],
    )
    report = {
        "config": args.config.as_posix(),
        "sheets": {period: photographs.sheets(period, codes) for period in ("1940", "1980", "2000")},
        "models": {"A": a, "C": c},
        "c_minus_a": difference,
        "selection": {"conditions": [x.model_dump() for x in selection], "selected": "C" if selected else "A"},
        "expected_macro_f1_2000": expected,
        "change": {
            "report_log_change_per_sheet": log_change(first["2000"].references, first["1940"].references).tolist(),
            "report": float(first["2000"].references.sum() / first["1940"].references.sum() - 1),
            "from_the_training_folds": change_from_training_folds(first["1940"].references, first["2000"].references, fold),
            "conditions": [x.model_dump() for x in follows],
            "c_follows_the_change": selected and all(x.holds for x in follows),
        },
    }
    out = args.out / "comparison.json"
    out.write_bytes((json.dumps(report, indent=2) + "\n").encode("utf-8"))
    for period, d in difference.items():
        interval = f"{d['value']:+.4f} ({d['low']:+.4f} to {d['high']:+.4f})"
        print(f"C minus A, {period}s: {interval}, higher on {d['sheets_where_c_is_higher']} of {d['sheets']} sheets")
    for x in [*selection, *follows]:
        print(f"{x.name}: {x.value:.4f}, {x.rule} {x.limit:g}: {'holds' if x.holds else 'fails'}")
    print(f"selected: {report['selection']['selected']}; C follows the change: {report['change']['c_follows_the_change']}")
    print(f"wrote {out.as_posix()}")


if __name__ == "__main__":
    main()
