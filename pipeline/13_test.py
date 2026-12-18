"""Evaluates model 2, model 1 and the baseline once on the test sheets of protocol 2.

Follows the section Test of docs/model_protocol_v2.md. Model 2 is the variant that
pipeline/09_cross_validate.py selected (out/model2/crossval.json), retrained on all 23
development sheets by pipeline/06_train.py (out/model2/<variant>/final/), at that variant's
threshold. Model 1 is epoch 27 of protocol 1 at threshold 0.15 (out/model/). The baseline is the
accepted candidates that pipeline/03_baseline.py found with config/baseline.yaml
(out/candidates/). The detections of all three inside the sheet mask are matched one to one to
the report points as in the cross-validation. Model 2 is also run on the former test sheets;
that result is reported apart, as the secondary evaluation.

The models predict on the device the final model was trained on. Each heatmap is written to
out/model2/test/heat/<method>/<sheet>.npz as soon as it is predicted, in float16 as in the
cross-validation, and scored from that copy. A heatmap that is already there is read, not
predicted again, so a stopped run resumes where it stopped. test.json is written last. Once it
exists the step does nothing, since the test sheets are evaluated once.

Usage:
    python pipeline/13_test.py --config config/model_v2.yaml
"""

import argparse
import json
from collections.abc import Callable
from datetime import datetime
from functools import cache
from pathlib import Path

import numpy as np
import torch
import yaml

from skanska_smavatten.baseline import BaselineConfig
from skanska_smavatten.crossval import match_counts, sheet_survival
from skanska_smavatten.heldout import (
    MethodSummary,
    SheetResult,
    baseline_detections,
    detections_on_sheet,
    report_counts,
    selected_model2,
    summarise_method,
)
from skanska_smavatten.model import UNet, find_peaks, predict_sheet
from skanska_smavatten.sheets import SheetData, load_sheet
from skanska_smavatten.training import environment, resolve_device


def check_crossval(crossval: dict, cfg: dict) -> None:
    """Stops unless crossval.json was scored with the configuration's matching rules.

    Raises:
        SystemExit: If a match radius, peak distance or survival radius differs.
    """
    for key in ("match_radius_m", "min_peak_distance_m", "survival_radius_m"):
        if crossval.get(key) != cfg[key]:
            raise SystemExit(f"crossval.json was scored with {key} {crossval.get(key)}, the configuration sets {cfg[key]}")


def final_run(run_dir: Path, variant: str, cfg: dict) -> dict:
    """The run.json of the final model, checked against the configuration.

    Args:
        run_dir: out/model2/<variant>/final.
        variant: The selected variant.
        cfg: The protocol 2 configuration.

    Returns:
        The run record.

    Raises:
        SystemExit: If the run is missing or unfinished, is a short test run, belongs to another
            variant or fold, used other bands, epochs, samples_per_epoch or seed than the
            configuration, or was not trained on exactly the 23 development sheets.
    """
    path = run_dir / "run.json"
    if not path.exists() or not (run_dir / "model.pt").exists():
        raise SystemExit(f"{run_dir} holds no finished final model; train it with pipeline/06_train.py --fold final")
    run = json.loads(path.read_text(encoding="utf-8"))
    if run.get("smoke_test"):
        raise SystemExit(f"{run_dir} is a short test run")
    if run.get("variant") != variant or run.get("fold") != "final":
        raise SystemExit(f"{path} is variant {run.get('variant')}, fold {run.get('fold')}; expected {variant}, final")
    bands = cfg["variants"][variant]["bands"]
    if run.get("bands") != bands:
        raise SystemExit(f"{path} used bands {run.get('bands')}; the configuration's variant {variant} uses {bands}")
    for key in ("epochs", "samples_per_epoch", "seed"):
        if run.get(key) != cfg[key]:
            raise SystemExit(f"{path}: {key} is {run.get(key)} in run.json and {cfg[key]} in the configuration")
    development = sorted(code for fold in cfg["split"]["development_folds"] for code in fold)
    if sorted(run.get("train_sheets", [])) != development:
        raise SystemExit(f"{path} was trained on {run.get('train_sheets')}, not on the 23 development sheets")
    return run


def check_model1(selection_json: Path, model1: dict) -> None:
    """Stops unless protocol 1's selection.json names the epoch and threshold the configuration gives model 1.

    Raises:
        SystemExit: If the file is missing or names another epoch or threshold.
    """
    if not selection_json.exists():
        raise SystemExit(f"{selection_json} is missing")
    selection = json.loads(selection_json.read_text(encoding="utf-8"))
    if (selection["epoch"], selection["threshold"]) != (model1["epoch"], model1["threshold"]):
        raise SystemExit(
            f"{selection_json} selected epoch {selection['epoch']} at {selection['threshold']};"
            f" the configuration gives model 1 as epoch {model1['epoch']} at {model1['threshold']}"
        )


def model_loader(weights: Path, base_width: int, device: torch.device) -> Callable[[], UNet]:
    """A function that loads a photo-only U-Net on first call and returns the same network afterwards."""

    @cache
    def load() -> UNet:
        model = UNet(base_width)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        return model.to(device)

    return load


def heatmap(path: Path, load: Callable[[], UNet], data: SheetData) -> tuple[np.ndarray, bool]:
    """The sheet's float16 heatmap, read from path or predicted and written there first.

    Returns:
        The heatmap and whether it was predicted now.

    Raises:
        SystemExit: If a heatmap read from path does not have the sheet's shape.
    """
    if path.exists():
        heat = np.load(path)["heat"]
        if heat.shape != data.mask.shape:
            raise SystemExit(f"{path} has shape {heat.shape}; the sheet {data.mask.shape}")
        return heat, False
    heat = predict_sheet(load(), data).astype(np.float16)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.stem + ".partial.npz")
    np.savez_compressed(partial, heat=heat)
    partial.replace(path)
    return heat, True


def print_method(title: str, results: list[SheetResult], summary: MethodSummary) -> None:
    """Prints one method's figures per sheet, then its macro F1 and pooled figures."""

    def share(value: float | None) -> str:
        return "-" if value is None else f"{value:.3f}"

    widths = (7, 5, 10, 8, 10, 7, 6, 9, 10)
    head = ("sheet", "A.3", "detections", "matched", "precision", "recall", "F1", "vanished", "surviving")
    print(f"\n{title}")
    print(" ".join(f"{h:>{w}}" for h, w in zip(head, widths, strict=True)))
    for r in [*results, summary]:
        cells = (getattr(r, "sheet", "pooled"), r.report_count, r.detections, r.matched)
        cells += (share(r.precision), share(r.recall), share(r.f1), share(r.recall_vanished), share(r.recall_surviving))
        print(" ".join(f"{c:>{w}}" for c, w in zip(cells, widths, strict=True)))
    print(f"macro F1 {summary.macro_f1:.3f} over {summary.sheets} sheets; the last line is pooled")


def main() -> None:
    """Predicts, scores and writes the test and the secondary evaluation of protocol 2."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config/model_v2.yaml"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--points", type=Path, default=Path("data/reference/report2005_points.csv"))
    parser.add_argument("--table", type=Path, default=Path("config/reference_a3.csv"))
    parser.add_argument("--model-dir", type=Path, default=Path("out/model2"))
    parser.add_argument("--model1-dir", type=Path, default=Path("out/model"))
    parser.add_argument("--candidates", type=Path, default=Path("out/candidates"))
    parser.add_argument("--baseline-config", type=Path, default=Path("config/baseline.yaml"))
    parser.add_argument("--out", type=Path, help="output directory (default <model-dir>/test)")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out = args.out or args.model_dir / "test"
    if (out / "test.json").exists():
        print(f"{(out / 'test.json').as_posix()} exists; the test sheets are evaluated once")
        return

    crossval = json.loads((args.model_dir / "crossval.json").read_text(encoding="utf-8"))
    check_crossval(crossval, cfg)
    variant, threshold = selected_model2(crossval)
    if cfg["variants"][variant]["bands"] != ["photo"]:
        raise SystemExit(
            f"variant {variant} reads bands {cfg['variants'][variant]['bands']}; this step reads the photo alone"
        )
    final_dir = args.model_dir / variant / "final"
    final = final_run(final_dir, variant, cfg)
    model1 = cfg["model1"]
    check_model1(args.model1_dir / "selection.json", model1)
    model1_weights = args.model1_dir / f"epoch_{model1['epoch']:02d}.pt"
    if not model1_weights.exists():
        raise SystemExit(f"{model1_weights} is missing")
    baseline_cfg = BaselineConfig(**yaml.safe_load(args.baseline_config.read_text(encoding="utf-8")))
    table = report_counts(args.table)

    device = resolve_device(final["device"])
    models = {
        "model2": (model_loader(final_dir / "model.pt", cfg["base_width"], device), threshold),
        "model1": (model_loader(model1_weights, cfg["base_width"], device), float(model1["threshold"])),
    }
    parts = {
        "test": (cfg["split"]["test"], ["model2", "model1", "baseline"]),
        "secondary_evaluation": (cfg["split"]["secondary_evaluation"], ["model2"]),
    }
    started = datetime.now().isoformat(timespec="seconds")
    results: dict[str, dict[str, list[SheetResult]]] = {
        part: {m: [] for m in methods} for part, (_, methods) in parts.items()
    }
    predicted, read = [], []
    for part, (sheets, methods) in parts.items():
        for code in sheets:
            data = load_sheet(args.prepared / f"{code}.npz")
            if data.offset_measured:
                raise SystemExit(f"{code} was prepared with a measured offset; the protocol keeps the frozen offset")
            surviving = sheet_survival(args.points, data, cfg["survival_radius_m"])
            for method in methods:
                if method == "baseline":
                    det = detections_on_sheet(baseline_detections(args.candidates, code, baseline_cfg), data)
                else:
                    load, t = models[method]
                    path = out / "heat" / method / f"{code}.npz"
                    heat, new = heatmap(path, load, data)
                    (predicted if new else read).append(path.relative_to(out).as_posix())
                    det = find_peaks(heat.astype(np.float32), data.mask, t, int(cfg["min_peak_distance_m"]))[:, :2]
                counts = match_counts(det, data, surviving, cfg["match_radius_m"])
                results[part][method].append(SheetResult(sheet=code, report_count=table[code], **counts.counts()))
            print(f"scored {code}", flush=True)

    report_parts = {}
    for part, by_method in results.items():
        report_parts[part] = {"sheets": parts[part][0], "methods": {}}
        for method, rows in by_method.items():
            summary = summarise_method(rows)
            report_parts[part]["methods"][method] = {
                "summary": summary.model_dump(),
                "sheets": {r.sheet: r.model_dump(exclude={"sheet"}) for r in rows},
            }
            print_method(f"{part.replace('_', ' ').capitalize()}, {method}", rows, summary)

    trained = ("train_sheets", "epochs", "samples_per_epoch", "seed", "device", "finished")
    report = {
        "config": args.config.as_posix(),
        "primary_metric": "macro_f1 over the test sheets",
        "match_radius_m": cfg["match_radius_m"],
        "min_peak_distance_m": cfg["min_peak_distance_m"],
        "survival_radius_m": cfg["survival_radius_m"],
        "methods": {
            "model2": {
                "variant": variant,
                "threshold": threshold,
                "weights": (final_dir / "model.pt").as_posix(),
                "trained": {k: final.get(k) for k in trained},
            },
            "model1": {
                "epoch": model1["epoch"],
                "threshold": float(model1["threshold"]),
                "weights": model1_weights.as_posix(),
            },
            "baseline": {"config": baseline_cfg.model_dump(), "candidates": args.candidates.as_posix()},
        },
        "prediction": {
            **environment(device),
            "started": started,
            "finished": datetime.now().isoformat(timespec="seconds"),
            "heatmaps_predicted": predicted,
            "heatmaps_read": read,
        },
        **report_parts,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {(out / 'test.json').as_posix()}")


if __name__ == "__main__":
    main()
