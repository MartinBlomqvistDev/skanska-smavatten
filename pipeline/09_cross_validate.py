"""Scores the out-of-fold heatmaps of protocol 2 and applies its selection rule.

Reads every finished cross-validation fold of each variant in the configuration: the folders
out/model2/<variant>/fold<k>/ that hold a run.json. Short test runs under out/model2/smoke/ and
the final model are not read. When a variant has finished folds, each of the 23 development
sheets must have exactly one out-of-fold heatmap; otherwise the run stops. A variant without a
finished fold is reported as absent, since the gating check may drop B before training.

Each heatmap is scored at every threshold in the configuration as docs/model_protocol_v2.md
sets out: detections, report points inside the sheet mask, points matched one to one,
precision, recall and F1, and recall on surviving and on vanished points. Each variant takes
the threshold with the highest macro-averaged F1, the lower threshold on a tie. When both
variants are complete, the three conditions for selecting B over A are checked. --forest takes
the CSV that pipeline/12_forest_share.py writes; the Spearman correlation between each sheet's F1
and its forest share is then reported too, and the shares used are stored with the results.

Writes out/model2/crossval.json and prints a summary.

Usage:
    python pipeline/09_cross_validate.py --config config/model_v2.yaml --forest out/forest_share.csv
    python pipeline/09_cross_validate.py --config config/model_v2.yaml
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from skanska_smavatten.crossval import (
    SheetScore,
    ThresholdSummary,
    choose_threshold,
    forest_correlation,
    score_sheet,
    select_b,
    sheet_survival,
    summarise,
)
from skanska_smavatten.sheets import load_sheet


def out_of_fold_heatmaps(variant_dir: Path, cfg: dict) -> tuple[dict[str, Path], list[dict]]:
    """The out-of-fold heatmap of every development sheet, from the finished folds of one variant.

    Args:
        variant_dir: out/model2/<variant>; its name is the variant.
        cfg: The protocol 2 configuration.

    Returns:
        Heatmap path per sheet code, and the run.json of each finished fold. Both are empty when
        no fold has finished.

    Raises:
        SystemExit: If a finished fold is a short test run, belongs to another variant or fold,
            was trained with other epochs, samples_per_epoch or seed than the configuration,
            holds out other sheets than the configuration's fold, or lacks a heatmap; or if the
            finished folds leave a development sheet without a heatmap.
    """
    folds = cfg["split"]["development_folds"]
    heat: dict[str, Path] = {}
    runs = []
    for run_json in sorted(variant_dir.glob("fold*/run.json")):
        run = json.loads(run_json.read_text(encoding="utf-8"))
        fold_dir = run_json.parent
        if run.get("smoke_test"):
            raise SystemExit(f"{fold_dir} is a short test run; those belong under smoke/")
        if run.get("variant") != variant_dir.name:
            raise SystemExit(f"{fold_dir}: run.json says variant {run.get('variant')}, the folder {variant_dir.name}")
        if fold_dir.name != f"fold{run['fold']}":
            raise SystemExit(f"{run_json} says fold {run['fold']}")
        for key in ("epochs", "samples_per_epoch", "seed"):
            if run.get(key) != cfg[key]:
                raise SystemExit(f"{fold_dir}: {key} is {run.get(key)} in run.json and {cfg[key]} in the configuration")
        expected = folds[int(run["fold"]) - 1]
        if sorted(run["held_out_sheets"]) != sorted(expected):
            raise SystemExit(f"{fold_dir} held out {run['held_out_sheets']}; the configuration's fold is {expected}")
        for code in run["held_out_sheets"]:
            path = fold_dir / "heat" / f"{code}.npz"
            if not path.exists():
                raise SystemExit(f"{path} is missing")
            if code in heat:
                raise SystemExit(f"{code} has two out-of-fold heatmaps: {heat[code]} and {path}")
            heat[code] = path
        runs.append(run)
    if runs:
        missing = [code for fold in folds for code in fold if code not in heat]
        if missing:
            done = ", ".join(r["fold"] for r in runs)
            raise SystemExit(f"{variant_dir}: finished folds {done} leave {missing} without an out-of-fold heatmap")
    return heat, runs


def read_forest_share(path: Path) -> dict[str, float]:
    """Forest share per sheet from a CSV with the columns sheet and forest_share."""
    with path.open(encoding="utf-8") as fh:
        return {r["sheet"]: float(r["forest_share"]) for r in csv.DictReader(fh)}


def print_summary(name: str, summaries: list[ThresholdSummary], chosen: float) -> None:
    """Prints one variant's scores per threshold, marking the chosen threshold."""
    print(f"\nVariant {name}, out of fold over {summaries[0].sheets} sheets")
    print(f"{'threshold':>10} {'macro F1':>9} {'precision':>10} {'recall':>7} {'F1':>6} {'vanished':>9} {'surviving':>10}")
    for s in summaries:
        mark = " *" if s.threshold == chosen else ""
        vanished = f"{s.recall_vanished:.3f}" if s.recall_vanished is not None else "-"
        surviving = f"{s.recall_surviving:.3f}" if s.recall_surviving is not None else "-"
        print(
            f"{s.threshold:>10} {s.macro_f1:>9.3f} {s.precision:>10.3f} {s.recall:>7.3f} {s.f1:>6.3f}"
            f" {vanished:>9} {surviving:>10}{mark}"
        )
    print("precision, recall, F1 and the recall on vanished and surviving points are pooled; * marks the chosen threshold")


def main() -> None:
    """Scores every complete variant, chooses its threshold, applies the selection rule and writes crossval.json."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config/model_v2.yaml"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--points", type=Path, default=Path("data/reference/report2005_points.csv"))
    parser.add_argument("--model-dir", type=Path, default=Path("out/model2"))
    parser.add_argument("--forest", type=Path, help="forest shares from pipeline/12_forest_share.py")
    parser.add_argument("--out", type=Path, help="output file (default <model-dir>/crossval.json)")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    folds = cfg["split"]["development_folds"]
    sheets = [code for fold in folds for code in fold]
    thresholds = sorted(cfg["thresholds"])
    forest = None
    if args.forest:
        shares = read_forest_share(args.forest)
        missing = [code for code in sheets if code not in shares]
        if missing:
            raise SystemExit(f"{args.forest} has no forest share for {missing}")
        forest = {code: shares[code] for code in sheets}

    complete, results = {}, {}
    for name in cfg["variants"]:
        heat, runs = out_of_fold_heatmaps(args.model_dir / name, cfg)
        if heat:
            complete[name] = heat
            keep = ("fold", "held_out_sheets", "epochs", "samples_per_epoch", "seed", "device", "finished")
            results[name] = {"status": "complete", "folds": [{k: r.get(k) for k in keep} for r in runs]}
        else:
            results[name] = {"status": "absent", "reason": f"no finished fold under {(args.model_dir / name).as_posix()}"}
    if not complete:
        raise SystemExit(f"no finished fold under {args.model_dir}")

    scored: dict[str, dict[float, list[SheetScore]]] = {name: {t: [] for t in thresholds} for name in complete}
    for code in sheets:
        data = load_sheet(args.prepared / f"{code}.npz")
        surviving = sheet_survival(args.points, data, cfg["survival_radius_m"])
        for name, heat_paths in complete.items():
            heat = np.load(heat_paths[code])["heat"]
            for score in score_sheet(heat, data, surviving, thresholds, cfg["match_radius_m"], cfg["min_peak_distance_m"]):
                scored[name][score.threshold].append(score)
        print(f"scored {code}", flush=True)

    chosen: dict[str, ThresholdSummary] = {}
    for name in complete:
        summaries = [summarise(scored[name][t]) for t in thresholds]
        chosen[name] = choose_threshold(summaries)
        at_chosen = {s.sheet: s.f1 for s in scored[name][chosen[name].threshold]}
        results[name] |= {
            "chosen_threshold": chosen[name].threshold,
            "thresholds": {
                str(t): {
                    "summary": summary.model_dump(exclude={"threshold"}),
                    "sheets": {s.sheet: s.model_dump(exclude={"sheet", "threshold"}) for s in scored[name][t]},
                }
                for t, summary in zip(thresholds, summaries, strict=True)
            },
            "forest_correlation": forest_correlation(at_chosen, forest).model_dump() if forest else None,
        }
        print_summary(name, summaries, chosen[name].threshold)

    if "A" in complete and "B" in complete:
        rule = cfg["select_b_if"]
        selection = select_b(
            scored["A"][chosen["A"].threshold],
            scored["B"][chosen["B"].threshold],
            rule["min_macro_f1_gain"],
            rule["min_sheets_better"],
            rule["max_vanished_recall_drop"],
        )
        selection_out = {"status": "applied", **selection.model_dump()}
        print("\nSelection of B over A, each at its own threshold")
        for c in selection.conditions:
            print(f"  {c.name}: {c.value:.4g}, {c.rule} {c.limit:g}: {'holds' if c.holds else 'fails'}")
        print(f"  B selected: {selection.b_selected}")
    else:
        absent = "A" if "A" not in complete else "B"
        selection_out = {"status": "not applied", "reason": f"variant {absent} is absent"}
        print(f"\nSelection not applied: variant {absent} is absent")

    if forest is None:
        print("Forest correlation not computed: no --forest file given")
    for name in complete:
        corr = results[name]["forest_correlation"]
        if corr:
            rho = "undefined" if corr["rho"] is None else f"{corr['rho']:.3f}"
            print(f"Variant {name}: Spearman rho {rho} between F1 and forest share over {corr['sheets']} sheets")

    out = args.out or args.model_dir / "crossval.json"
    report = {
        "config": args.config.as_posix(),
        "match_radius_m": cfg["match_radius_m"],
        "min_peak_distance_m": cfg["min_peak_distance_m"],
        "survival_radius_m": cfg["survival_radius_m"],
        "thresholds": thresholds,
        "forest": {"file": args.forest.as_posix(), "shares": forest} if forest else None,
        "variants": results,
        "selection": selection_out,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out.as_posix()}")


if __name__ == "__main__":
    main()
