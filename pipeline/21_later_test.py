"""Runs model 2 unchanged on the later photographs, once, and compares with the report's later counts.

Follows docs/later_photos_protocol.md with the fixed values in config/later_photos.yaml, on the
sheets that pipeline/20_later_photos.py prepared. A development sheet is predicted by the fold
model that was trained without it, the other seven sheets by the final model. The two other
training seeds predict the development sheets in the 2000s photographs. The rule-based
baseline runs on the same photographs, scaled to the grey levels of the 1940s ones.

Model 2's stored 1940s heatmaps give the comparison: the expected macro F1, the 1940s AUC and the
change in the number of detections. The 2000s are the main test and the only one with a reading.
The 1980s are secondary and get the same measures.

The step stops before any prediction if a photograph is missing or failed its checks. Each
heatmap is written to out/later/heat/<period>/<seed>/<sheet>.npz as soon as it is predicted, and the
baseline's detections to out/later/baseline/<period>/<sheet>.npy. A stopped run resumes from
there, and stops if such a file is older than its photograph. results.json is written last. Once
it exists the step does nothing.

Usage:
    python pipeline/21_later_test.py --config config/later_photos.yaml
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from functools import cache
from pathlib import Path

import numpy as np
import torch
import yaml

from skanska_smavatten.baseline import BaselineConfig, detect
from skanska_smavatten.crossval import inside_mask, seed_run, surviving_mask
from skanska_smavatten.heldout import detections_on_sheet, report_counts
from skanska_smavatten.landcover import burn, forest_polygons, raster_bounds, water_polygons
from skanska_smavatten.later_scoring import (
    Estimate,
    auc_terms,
    draw_sheets,
    estimate,
    expected_counts,
    f1_from_counts,
    highest_within,
    paired_area,
    pooled_ratio,
    reading_question_1,
    reading_question_2,
    recall_factor,
    scale_to_1940,
)
from skanska_smavatten.model import UNet, find_peaks, match_pairs, predict_sheet, scores
from skanska_smavatten.reference import load_points
from skanska_smavatten.sheets import SheetData, load_sheet, split_sheets, world_to_pixels
from skanska_smavatten.training import environment
from skanska_smavatten.visibility import disc_share, forest_class


class Weights:
    """The trained networks of variant A: which one may predict a sheet, and its loaded weights.

    Args:
        cfg: The test's configuration.
        model_cfg: The protocol 2 configuration.
        model_dir: Directory of protocol 2's runs, such as out/model2.
    """

    def __init__(self, cfg: dict, model_cfg: dict, model_dir: Path) -> None:
        self.cfg, self.model_cfg, self.model_dir = cfg, model_cfg, model_dir
        self.fold = {code: k + 1 for k, fold in enumerate(model_cfg["split"]["development_folds"]) for code in fold}
        self.load = cache(self._load)

    def run_dir(self, sheet: str, seed: int) -> Path:
        """The run whose model predicts a sheet: the fold that held it out, or the final model."""
        root = self.model_dir if seed == self.model_cfg["seed"] else seed_run(self.model_cfg, seed, self.model_dir)[1]
        return root / self.cfg["variant"] / (f"fold{self.fold[sheet]}" if sheet in self.fold else "final")

    def check(self, sheet: str, seed: int) -> None:
        """Stops unless the sheet's run is finished, follows the configuration and was not trained on the sheet."""
        run_dir = self.run_dir(sheet, seed)
        if not (run_dir / "run.json").exists() or not (run_dir / "model.pt").exists():
            raise SystemExit(f"{run_dir} holds no finished model")
        run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        wanted = {"variant": self.cfg["variant"], "seed": seed, "epochs": self.model_cfg["epochs"], "bands": ["photo"]}
        if run.get("smoke_test") or any(run.get(k) != v for k, v in wanted.items()):
            raise SystemExit(f"{run_dir / 'run.json'} does not follow the configuration")
        if sheet in run["train_sheets"]:
            raise SystemExit(f"{run_dir} was trained on {sheet}")

    def _load(self, run_dir: Path) -> UNet:
        model = UNet(self.model_cfg["base_width"])
        model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True))
        return model.to(self.cfg["device"])

    def heatmap_1940(self, sheet: str) -> np.ndarray:
        """The stored heatmap of the sheet's 1940s photograph."""
        folder = self.run_dir(sheet, self.cfg["seed"]) if sheet in self.fold else self.model_dir / "test"
        path = folder / "heat" / ("" if sheet in self.fold else "model2") / f"{sheet}.npz"
        return np.load(path)["heat"].astype(np.float32)


def is_current(path: Path, photo: Path) -> bool:
    """Whether an output exists already; stops if it is older than the photograph it was made from."""
    if path.exists() and path.stat().st_mtime < photo.stat().st_mtime:
        raise SystemExit(f"{path} is older than {photo}; give a new run its own --out")
    return path.exists()


def predicted(path: Path, photo: Path, weights: Weights, sheet: SheetData, seed: int) -> np.ndarray:
    """The heatmap of a later photograph, read from path or predicted and written there first."""
    if not is_current(path, photo):
        heat = predict_sheet(weights.load(weights.run_dir(sheet.sheet, seed)), sheet).astype(np.float16)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.stem + ".partial.npz")
        np.savez_compressed(partial, heat=heat)
        partial.replace(path)
        print(f"predicted {path.as_posix()}", flush=True)
    heat = np.load(path)["heat"].astype(np.float32)
    if heat.shape != sheet.mask.shape:
        raise SystemExit(f"{path} has shape {heat.shape}; the sheet {sheet.mask.shape}")
    return heat


def sheet_row(
    old: SheetData,
    later: SheetData,
    heat_1940: np.ndarray,
    heat: np.ndarray,
    period: str,
    cfg: dict,
    args: argparse.Namespace,
) -> dict[str, np.ndarray | float]:
    """Everything the measures need from one sheet and period.

    The 1940s points are compared with the 1940s photograph at the positions used in protocol 2,
    and with the later photograph and today's map at the shift measured for that.

    surviving_mask tells which positions have any of the others within a radius, so it also gives the
    points with a detection near them.

    Returns:
        Counts per sheet and arrays per point, by name.
    """
    radius, t, distance = cfg["match_radius_m"], cfg["threshold"], cfg["min_peak_distance_m"]
    printed = load_points(args.points, old.sheet, "1940", apply_offset=False)
    points_1940 = printed + np.array(cfg["print_offset_m"]["1940"])
    points_later = load_points(args.points, old.sheet, period, apply_offset=False) + np.array(cfg["print_offset_m"][period])
    peaks_1940 = find_peaks(heat_1940, old.mask, t, distance)[:, :2]
    peaks = find_peaks(heat, later.mask, t, distance)[:, :2]

    water = water_polygons(args.land_cover, raster_bounds(old))
    centroids = np.array([(p.centroid.x, p.centroid.y) for p in water]).reshape(-1, 2)
    areas = np.array([p.area for p in water])
    classes = yaml.safe_load(Path(cfg["forest_classes"]).read_text(encoding="utf-8"))
    forest = burn(forest_polygons(args.land_cover, raster_bounds(old)), old)

    in_1940 = inside_mask(old.points, old.mask)
    refs_1940 = old.points[in_1940]
    matched_1940 = np.zeros(len(refs_1940), bool)
    matched_1940[match_pairs(peaks_1940, refs_1940, radius)[1]] = True
    area_1940 = paired_area(points_1940[in_1940], centroids, areas, cfg["offset_measurement"]["pair_radius_m"])

    in_later = inside_mask(later.points, later.mask)
    refs = later.points[in_later]
    matched = np.zeros(len(refs), bool)
    matched[match_pairs(peaks, refs, radius)[1]] = True

    on_later = world_to_pixels(points_1940, later.transform)
    both = in_1940 & inside_mask(on_later, later.mask)
    shares = [disc_share(forest, r, c, classes["forest_radius_m"]) for r, c in on_later[both].round().astype(int).tolist()]
    return {
        "detections_1940": len(peaks_1940),
        "references_1940": len(refs_1940),
        "matched_1940": int(matched_1940.sum()),
        "small_1940": int((area_1940 < cfg["size_split_m2"]).sum()),
        "small_matched_1940": int((matched_1940 & (area_1940 < cfg["size_split_m2"])).sum()),
        "large_1940": int((area_1940 >= cfg["size_split_m2"]).sum()),
        "large_matched_1940": int((matched_1940 & (area_1940 >= cfg["size_split_m2"])).sum()),
        "detections": len(peaks),
        "references": len(refs),
        "references_outside": int((~in_later).sum()),
        "matched": int(matched.sum()),
        "km2": float(later.mask.sum() / 1e6),
        "km2_1940": float(old.mask.sum() / 1e6),
        "matched_flags": matched,
        "had_1940s_point": surviving_mask(points_later[in_later], points_1940, cfg["survival_radius_m"]),
        "area_today": paired_area(points_later[in_later], centroids, areas, cfg["offset_measurement"]["pair_radius_m"]),
        "surviving": surviving_mask(points_1940[both], points_later, cfg["survival_radius_m"]),
        "forest": np.array([forest_class(s, classes["open_below"], classes["woodland_from"]) for s in shares]),
        "score": highest_within(heat, on_later[both], cfg["score_radius_m"]),
        "score_1940": highest_within(heat_1940, old.points[both], cfg["score_radius_m"]),
        "detected": surviving_mask(on_later[both], peaks, radius),
        "detected_1940": surviving_mask(old.points[both], peaks_1940, radius),
    }


def baseline_positions(photo: Path, photo_1940: Path, path: Path, config: BaselineConfig) -> None:
    """Runs the baseline on a later photograph scaled to the 1940s grey levels, unless path exists.

    Args:
        photo: The prepared sheet with the later photograph.
        photo_1940: The prepared sheet with the 1940s photograph.
        path: Output .npy file with the accepted detections as easting and northing.
        config: The baseline's parameters.
    """
    if is_current(path, photo):
        return
    later = load_sheet(photo)
    candidates, _, _ = detect(scale_to_1940(later, load_sheet(photo_1940)), later.transform, later.sheet, config)
    accepted = [(c.easting, c.northing) for c in candidates if c.accepted and c.inside_sheet]
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.stem + ".partial.npy")
    np.save(partial, np.array(accepted, dtype=float).reshape(-1, 2))
    partial.replace(path)


def baseline_counts(path: Path, later: SheetData, radius: float) -> tuple[int, int]:
    """The baseline's detections inside the sheet mask, and how many match a report point one to one."""
    found = detections_on_sheet(np.load(path), later)
    return len(found), len(match_pairs(found, later.points[inside_mask(later.points, later.mask)], radius)[0])


def recall_by_group(rows: list[dict], cfg: dict) -> dict[str, dict[str, int | float]]:
    """Pooled recall of the later points by whether they had a 1940s point and by today's water area."""
    flags, had, area = (np.concatenate([r[k] for r in rows]) for k in ("matched_flags", "had_1940s_point", "area_today"))
    groups = {
        "with a 1940s point within the survival radius": had,
        "without one": ~had,
        "on water below the size limit today": area < cfg["size_split_m2"],
        "on larger water today": area >= cfg["size_split_m2"],
        "without a water surface today": np.isnan(area),
    }
    return {
        name: {"matched": int(flags[g].sum()), "points": int(g.sum()), "recall": float(flags[g].mean()) if g.any() else 0.0}
        for name, g in groups.items()
    }


def period_measures(
    rows: list[dict],
    baseline: list[tuple[int, int]],
    table: tuple[np.ndarray, np.ndarray],
    factor: float,
    cfg: dict,
) -> dict:
    """All measures of one period over its sheets, with intervals over drawn sheets.

    Args:
        rows: One sheet_row per sheet.
        baseline: The baseline's detections and matches per sheet.
        table: The counts of table A.3 per sheet in the 1940s and in the period.
        factor: Recall relative to the 1940s, adjusted for larger waters.
        cfg: The test's configuration.

    Returns:
        The measures by name; every estimate as value, low and high.
    """
    boot = cfg["bootstrap"]
    draws = draw_sheets(len(rows), boot["samples"], boot["seed"])

    def column(name: str) -> np.ndarray:
        return np.array([r[name] for r in rows], dtype=float)

    def est(measure) -> Estimate:
        return estimate(measure, draws, boot["interval"])

    d40, r40, m40 = column("detections_1940"), column("references_1940"), column("matched_1940")
    d, r, m = column("detections"), column("references"), column("matched")
    f1, f1_1940 = f1_from_counts(d, r, m), f1_from_counts(d40, r40, m40)
    f1_base = f1_from_counts(np.array([b[0] for b in baseline]), r, np.array([b[1] for b in baseline]))
    n_1940, n_later = (np.asarray(t, float) for t in table)

    expected = {name: expected_counts(d40, r40, m40, n_later, k) for name, k in (("unadjusted", 1.0), ("adjusted", factor))}
    f1_expected = {name: f1_from_counts(found, n_later, hits) for name, (hits, found) in expected.items()}

    auc = {
        k: pooled_ratio(np.array([auc_terms(x[k], x["surviving"], x["forest"]) for x in rows]))
        for k in ("score", "score_1940")
    }
    surviving = np.concatenate([x["surviving"] for x in rows])
    detected, detected_1940 = (np.concatenate([x[k] for x in rows]) for k in ("detected", "detected_1940"))
    q1 = {
        "macro_f1": est(lambda i: f1[i].mean(1)),
        "macro_f1_1940": est(lambda i: f1_1940[i].mean(1)),
        "macro_f1_baseline": est(lambda i: f1_base[i].mean(1)),
        "expected_unadjusted": est(lambda i: f1_expected["unadjusted"][i].mean(1)),
        "expected_adjusted": est(lambda i: f1_expected["adjusted"][i].mean(1)),
        "minus_baseline": est(lambda i: (f1 - f1_base)[i].mean(1)),
        "minus_expected_unadjusted": est(lambda i: (f1 - f1_expected["unadjusted"])[i].mean(1)),
        "minus_expected_adjusted": est(lambda i: (f1 - f1_expected["adjusted"])[i].mean(1)),
        "recall": est(lambda i: m[i].sum(1) / r[i].sum(1)),
        "recall_1940": est(lambda i: m40[i].sum(1) / r40[i].sum(1)),
        "precision": est(lambda i: m[i].sum(1) / d[i].sum(1)),
        "precision_1940": est(lambda i: m40[i].sum(1) / d40[i].sum(1)),
    }
    unmatched = {"unmatched_per_km2": (d - m, "km2"), "unmatched_per_km2_1940": (d40 - m40, "km2_1940")}
    return {
        "sheets": len(rows),
        "counts": {k: int(column(k).sum()) for k in ("detections", "references", "matched", "references_outside")}
        | {k: int(column(k).sum()) for k in ("detections_1940", "references_1940", "matched_1940")}
        | {"detections_baseline": sum(b[0] for b in baseline), "matched_baseline": sum(b[1] for b in baseline)}
        | {name: float(extra.sum() / column(area).sum()) for name, (extra, area) in unmatched.items()},
        "recall_factor": factor,
        "question_1": {k: v.model_dump() for k, v in q1.items()},
        "recall_by_group": recall_by_group(rows, cfg),
        "question_2": {
            "auc": est(auc["score"]).model_dump(),
            "auc_1940": est(auc["score_1940"]).model_dump(),
            "minus_1940": est(lambda i: auc["score"](i) - auc["score_1940"](i)).model_dump(),
            "surviving": {"points": int(surviving.sum())}
            | {"detected": int(detected[surviving].sum()), "detected_1940": int(detected_1940[surviving].sum())},
            "vanished": {"points": int((~surviving).sum())}
            | {"detected": int(detected[~surviving].sum()), "detected_1940": int(detected_1940[~surviving].sum())},
        },
        "change_since_1940s": {
            "report": float(n_later.sum() / n_1940.sum() - 1),
            "detections": est(lambda i: d[i].sum(1) / d40[i].sum(1) - 1).model_dump(),
            "expected_unadjusted": est(lambda i: expected["unadjusted"][1][i].sum(1) / d40[i].sum(1) - 1).model_dump(),
            "expected_adjusted": est(lambda i: expected["adjusted"][1][i].sum(1) / d40[i].sum(1) - 1).model_dump(),
        },
    }


def add_readings(measures: dict) -> None:
    """Adds the protocol's two readings to the measures of the main test."""
    q1 = {k: Estimate(**v) for k, v in measures["question_1"].items()}
    q2 = {k: Estimate(**measures["question_2"][k]) for k in ("auc", "minus_1940")}
    measures["question_1"]["reading"] = reading_question_1(
        q1["minus_baseline"], q1["minus_expected_adjusted"], q1["minus_expected_unadjusted"]
    )
    measures["question_2"]["reading"] = reading_question_2(q2["auc"], q2["minus_1940"])


def show(period: str, measures: dict) -> None:
    """Prints one period's estimates."""
    print(f"\n{period}s photographs, {measures['sheets']} sheets\n{json.dumps(measures['counts'])}")
    for part in ("question_1", "question_2", "change_since_1940s"):
        for name, v in measures[part].items():
            if isinstance(v, dict) and "low" in v:
                print(f"{part:<20} {name:<28} {v['value']:7.3f}  ({v['low']:.3f} to {v['high']:.3f})")
            else:
                print(f"{part:<20} {name:<28} {v if isinstance(v, str) else json.dumps(v)}")
    for name, v in measures["recall_by_group"].items():
        print(f"recall {name}: {v['matched']} of {v['points']}")


def main() -> None:
    """Checks the inputs, predicts, scores and writes the results."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config/later_photos.yaml"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--later", type=Path, default=Path("data/later_photos"))
    parser.add_argument("--points", type=Path, default=Path("data/reference/report2005_points.csv"))
    parser.add_argument("--table", type=Path, default=Path("config/reference_a3.csv"))
    parser.add_argument("--land-cover", type=Path, default=Path("data/topografi10/mark/mark_ln12.gpkg"))
    parser.add_argument("--model-dir", type=Path, default=Path("out/model2"))
    parser.add_argument("--out", type=Path, default=Path("out/later"))
    parser.add_argument("--workers", type=int, default=4, help="sheets the baseline runs on at the same time")
    args = parser.parse_args()
    result_path = args.out / "results.json"
    if result_path.exists():
        print(f"{result_path.as_posix()} exists; the test runs once")
        return
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_config = Path(cfg["model_config"])
    model_cfg = yaml.safe_load(model_config.read_text(encoding="utf-8"))
    baseline_cfg = BaselineConfig(**yaml.safe_load(Path(cfg["baseline"]).read_text(encoding="utf-8")))
    weights = Weights(cfg, model_cfg, args.model_dir)
    development = split_sheets(model_config, ("development_folds",))
    sheets = {
        period: [c for c in split_sheets(model_config) if c[:2] not in photo.get("missing_squares", [])]
        for period, photo in cfg["photographs"].items()
    }
    main_period = next(p for p, photo in cfg["photographs"].items() if photo["role"] == "main")
    if next(iter(sheets)) != main_period or len(sheets[main_period]) != len(split_sheets(model_config)):
        raise SystemExit("the main period must come first and cover every sheet")
    logs = {period: json.loads((args.later / f"{period}.json").read_text(encoding="utf-8"))["sheets"] for period in sheets}
    for period, codes in sheets.items():
        log = logs[period]
        bad = [c for c in codes if c not in log or log[c]["faults"] or not later_path(args, period, c).exists()]
        if bad or len(codes) != cfg["photographs"][period]["sheets"]:
            raise SystemExit(f"the {period}s photographs are not ready: {bad}")
        for code in codes:
            weights.check(code, cfg["seed"])
    for seed in cfg["repeat_seeds"]:
        for code in development:
            weights.check(code, seed)

    started = datetime.now().isoformat(timespec="seconds")
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [
            pool.submit(
                baseline_positions,
                later_path(args, period, code),
                args.prepared / f"{code}.npz",
                args.out / "baseline" / period / f"{code}.npy",
                baseline_cfg,
            )
            for period, codes in sheets.items()
            for code in codes
        ]
        for job in as_completed(jobs):
            job.result()
    print("the baseline is done on every sheet", flush=True)

    results = {}
    for period, codes in sheets.items():
        rows, baseline = [], []
        for code in codes:
            old, later = load_sheet(args.prepared / f"{code}.npz"), load_sheet(later_path(args, period, code))
            path = args.out / "heat" / period / str(cfg["seed"]) / f"{code}.npz"
            heat = predicted(path, later_path(args, period, code), weights, later, cfg["seed"])
            rows.append(sheet_row(old, later, weights.heatmap_1940(code), heat, period, cfg, args))
            baseline.append(baseline_counts(args.out / "baseline" / period / f"{code}.npy", later, cfg["match_radius_m"]))
            print(f"{period}s {code} scored", flush=True)
        table = tuple(np.array([report_counts(args.table, e)[c] for c in codes]) for e in ("1940", period))
        if period == main_period:  # recall by size is pooled over all 30 sheets, for both periods
            by_size = [
                tuple(sum(r[f"{size}{k}_1940"] for r in rows) for k in ("_matched", "")) for size in ("small", "large")
            ]
        shares = [below / total for below, total in (cfg["waters_below_size_split"][e] for e in ("1940", period))]
        results[period] = period_measures(rows, baseline, table, recall_factor(*by_size, *shares), cfg)
        results[period]["per_sheet"] = {
            code: {k: v for k, v in row.items() if not isinstance(v, np.ndarray)}
            | scores(row["detections"], row["references"], row["matched"])
            | {"unmatched_per_km2": (row["detections"] - row["matched"]) / row["km2"]}
            | {"detections_baseline": b[0], "matched_baseline": b[1], "flight_year": logs[period][code]["years"][0]}
            | {k: logs[period][code][k] for k in ("share_of_sheet", "share_of_1940s_cover")}
            for code, row, b in zip(codes, rows, baseline, strict=True)
        }
    add_readings(results[main_period])

    seeds = {}
    for seed in [cfg["seed"], *cfg["repeat_seeds"]]:
        counts, terms = [], []
        for code in development:
            old, later = load_sheet(args.prepared / f"{code}.npz"), load_sheet(later_path(args, main_period, code))
            path = args.out / "heat" / main_period / str(seed) / f"{code}.npz"
            heat = predicted(path, later_path(args, main_period, code), weights, later, seed)
            row = sheet_row(old, later, weights.heatmap_1940(code), heat, main_period, cfg, args)
            counts.append((row["detections"], row["references"], row["matched"]))
            terms.append(auc_terms(row["score"], row["surviving"], row["forest"]))
        total = np.sum(terms, axis=0)
        macro_f1 = float(f1_from_counts(*np.array(counts).T).mean())
        seeds[str(seed)] = {"macro_f1": macro_f1, "auc": float(total[0] / total[1])}
        print(f"seed {seed}, 23 development sheets: macro F1 {macro_f1:.3f}, AUC {total[0] / total[1]:.3f}", flush=True)

    for period, measures in results.items():
        show(period, measures)
    report = {
        "config": args.config.as_posix(),
        "run": {
            **environment(torch.device(cfg["device"])),
            "started": started,
            "finished": datetime.now().isoformat(timespec="seconds"),
        },
        "periods": results,
        "seeds_on_development_sheets": seeds,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    result_path.write_bytes((json.dumps(report, indent=2) + "\n").encode("utf-8"))
    print(f"wrote {result_path.as_posix()}")


def later_path(args: argparse.Namespace, period: str, sheet: str) -> Path:
    """Where pipeline/20_later_photos.py writes a prepared later sheet."""
    return args.later / "prepared" / period / f"{sheet}.npz"


if __name__ == "__main__":
    main()
