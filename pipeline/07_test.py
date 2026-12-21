"""Runs the selected model once on the test sheets and scores it against the report.

Reads the epoch and threshold chosen on validation from out/model/selection.json, predicts each
test sheet, and writes per-sheet detections and a summary. Run it once; the protocol forbids
tuning on its result.

Usage:
    python pipeline/07_test.py --config config/model.yaml
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from skanska_smavatten.evaluation import percent_error
from skanska_smavatten.model import UNet, find_peaks, match_count, predict_sheet, scores
from skanska_smavatten.sheets import load_sheet


def main() -> None:
    """Scores the selected checkpoint on the test sheets and writes detections, heatmaps and a summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/model.yaml"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--model-dir", type=Path, default=Path("out/model"))
    parser.add_argument("--table", type=Path, default=Path("config/reference_a3.csv"))
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    selection = json.loads((args.model_dir / "selection.json").read_text(encoding="utf-8"))
    table = {(r["sheet"], r["epoch"]): r for r in csv.DictReader(args.table.open(encoding="utf-8"))}

    model = UNet(cfg["base_width"])
    model.load_state_dict(torch.load(args.model_dir / f"epoch_{selection['epoch']:02d}.pt", weights_only=True))
    out_dir = args.model_dir / "test"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, totals = [], [0, 0, 0]
    for sheet in cfg["split"]["test"]:
        s = load_sheet(args.prepared / f"{sheet}.npz")
        heat = predict_sheet(model, s)
        det = find_peaks(heat, s.mask, selection["threshold"])
        idx = np.clip(s.points.round().astype(int), 0, np.array(s.mask.shape) - 1)
        refs = s.points[s.mask[idx[:, 0], idx[:, 1]]]
        matched = match_count(det[:, :2], refs, cfg["match_radius_m"])
        report_count = int(table[(sheet, "1940")]["count"])
        row = {
            "sheet": sheet,
            "report_count": report_count,
            "report_points": len(refs),
            "detections": len(det),
            "count_error_pct": percent_error(len(det), report_count),
            "matched": matched,
            **{k: round(v, 3) for k, v in scores(len(det), len(refs), matched).items()},
        }
        rows.append(row)
        totals = [totals[0] + len(det), totals[1] + len(refs), totals[2] + matched]
        print(json.dumps(row), flush=True)

        east, north = s.transform * (det[:, 1] + 0.5, det[:, 0] + 0.5)
        with (out_dir / f"{sheet}_detections.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["easting", "northing", "score"])
            for e, n, sc in zip(np.asarray(east), np.asarray(north), det[:, 2], strict=True):
                w.writerow([round(float(e), 1), round(float(n), 1), round(float(sc), 4)])
        np.save(out_dir / f"{sheet}_heatmap.npy", heat.astype(np.float16))

    pooled = {"detections": totals[0], "report_points": totals[1], "matched": totals[2], **scores(*totals)}
    summary = {"selection": selection, "sheets": rows, "pooled": pooled}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"pooled": pooled}), flush=True)


if __name__ == "__main__":
    main()
