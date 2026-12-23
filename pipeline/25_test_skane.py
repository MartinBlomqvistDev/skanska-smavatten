"""Scores the final models A and C of protocol 3 on the test sheets in Skåne.

Runs only if C is selected in out/model3/comparison.json (pipeline/24_compare_periods.py). Both
models are trained on all 23 development sheets with three seeds each. Every final model uses
the threshold chosen for its model and seed in the cross-validation. The four test sheets and,
reported apart, the three former test sheets are scored in all their photographs
(docs/model_protocol_v3.md, section Test sheets in Skåne). A's results on these sheets were known
when the protocol was written, so they are not an independent test. The result does not change
the selection.

With --check-a only A's first seed is scored. Its results are known from pipeline/13_test.py
and pipeline/21_later_test.py. Nothing is written then, apart from the heatmaps.

Writes out/model3/test_skane.json. Once that file exists the step does nothing.

Usage:
    python pipeline/25_test_skane.py --check-a
    python pipeline/25_test_skane.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from skanska_smavatten.comparison import final_model
from skanska_smavatten.crossval import inside_mask
from skanska_smavatten.model import UNet, find_peaks, match_count, predict_sheet, scores
from skanska_smavatten.periods import Photographs
from skanska_smavatten.training import environment, resolve_device

PERIODS = ("1940", "1980", "2000")


def run_directory(model: str, seed: int, base: dict, args: argparse.Namespace) -> Path:
    """Where step 06 or step 22 put a final model."""
    if model == "C":
        return args.out / "C" / str(seed) / "final"
    return (args.model_a if seed == base["seed"] else args.model_a / "seeds" / str(seed)) / "A" / "final"


def score_model(
    weights: Path,
    threshold: float,
    sheets: list[str],
    heat_dir: Path,
    photographs: Photographs,
    base: dict,
    device: torch.device,
) -> dict:
    """One final model on every photograph of the sheets.

    Args:
        weights: The trained network.
        threshold: The threshold chosen for this model and seed.
        sheets: Sheet codes.
        heat_dir: Where the heatmaps are kept, one folder per period.
        photographs: The prepared photographs.
        base: The configuration of protocol 2, with the network and the distances.
        device: Device to predict on.

    Returns:
        Per period and sheet: detections, references, matched, precision, recall and f1.
    """
    network = UNet(base["base_width"])
    network.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    network = network.to(device).eval()
    result: dict = {}
    for period in PERIODS:
        for code in photographs.sheets(period, sheets):
            data = photographs.load(period, code)
            heat = predict_sheet(network, data).astype(np.float16)
            (heat_dir / period).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(heat_dir / period / f"{code}.npz", heat=heat)
            points = data.points[inside_mask(data.points, data.mask)]
            peaks = find_peaks(heat.astype(np.float32), data.mask, threshold, int(base["min_peak_distance_m"]))
            matched = match_count(peaks, points, base["match_radius_m"])
            counts = {"detections": len(peaks), "references": len(points), "matched": matched}
            result.setdefault(period, {})[code] = counts | scores(len(peaks), len(points), matched)
    return result


def summarise(per_seed: dict[str, dict], sheets: list[str]) -> dict:
    """Macro F1, precision and recall per period over some sheets, for each seed and as means over the seeds."""
    summary = {}
    for period in PERIODS:
        rows = {seed: [r for code, r in result[period].items() if code in sheets] for seed, result in per_seed.items()}
        total = {
            seed: {k: sum(r[k] for r in v) for k in ("detections", "references", "matched")} for seed, v in rows.items()
        }
        macro = {seed: float(np.mean([r["f1"] for r in v])) for seed, v in rows.items()}
        summary[period] = {
            "sheets": len(next(iter(rows.values()))),
            "macro_f1": float(np.mean(list(macro.values()))),
            "macro_f1_per_seed": macro,
            "precision": float(np.mean([t["matched"] / max(t["detections"], 1) for t in total.values()])),
            "recall": float(np.mean([t["matched"] / t["references"] for t in total.values()])),
            "totals_per_seed": total,
        }
    return summary


def main() -> None:
    """Scores the final models and writes test_skane.json."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config/model_v3.yaml"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--later", type=Path, default=Path("data/later_photos"))
    parser.add_argument("--model-a", type=Path, default=Path("out/model2"), help="model A's runs")
    parser.add_argument("--out", type=Path, default=Path("out/model3"))
    parser.add_argument("--device", choices=["cpu", "mps"], help="overrides the device in the configuration")
    parser.add_argument("--check-a", action="store_true", help="only score A's first seed, whose results are known")
    args = parser.parse_args()
    out = args.out / "test_skane.json"
    if out.exists():
        print(f"{out.as_posix()} exists; the test sheets are scored once")
        return
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base = yaml.safe_load(Path(cfg["base_config"]).read_text(encoding="utf-8"))
    settings = yaml.safe_load(Path(cfg["later_photos_config"]).read_text(encoding="utf-8"))
    comparison = json.loads((args.out / "comparison.json").read_text(encoding="utf-8"))
    if comparison["selection"]["selected"] != "C":
        raise SystemExit("C is not selected; no final models are scored")
    device = resolve_device(args.device or base["device"])
    groups = {"test": cfg["skane_test"]["sheets"], "former_test": cfg["skane_test"]["secondary"]}
    wanted = [("A", base["seed"])] if args.check_a else [(m, seed) for m in ("A", "C") for seed in cfg["seeds"]]
    weights = {(m, seed): final_model(run_directory(m, seed, base, args), m, base, seed) for m, seed in wanted}

    results: dict = {}
    for (m, seed), path in weights.items():
        threshold = comparison["models"][m]["thresholds"][str(seed)]
        photographs = Photographs(args.prepared, args.later, settings)
        heat_dir = args.out / "test_heat" / m / str(seed)
        sheets = [code for codes in groups.values() for code in codes]
        results.setdefault(m, {})[str(seed)] = score_model(path, threshold, sheets, heat_dir, photographs, base, device)
        print(f"scored {m}, seed {seed}, threshold {threshold}", flush=True)
    summary = {name: {m: summarise(results[m], codes) for m in results} for name, codes in groups.items()}
    for name, by_model in summary.items():
        for m, periods in by_model.items():
            for period, s in periods.items():
                seeds = ", ".join(f"{v:.3f}" for v in s["macro_f1_per_seed"].values())
                print(f"{name}, {m}, {period}s, {s['sheets']} sheets: macro F1 {s['macro_f1']:.3f} ({seeds}), ", end="")
                print(f"precision {s['precision']:.3f}, recall {s['recall']:.3f}")
    if args.check_a:
        return
    lower = [
        p for p in cfg["threshold_periods"] if summary["test"]["C"][p]["macro_f1"] < summary["test"]["A"][p]["macro_f1"]
    ]
    report = {"config": args.config.as_posix(), "sheets": groups, "summary": summary, "c_scores_below_a_in": lower}
    out.write_text(
        json.dumps(report | {"per_sheet": results, "run": environment(device)}, indent=2), encoding="utf-8", newline="\n"
    )
    print(f"C scores below A on the test sheets in: {lower or 'neither period'}")
    print(f"wrote {out.as_posix()}")


if __name__ == "__main__":
    main()
