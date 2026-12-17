"""Prepares sheets for the model: mosaic, sheet mask and reference points with their offset.

With config/model.yaml (protocol 1), every sheet is prepared. Training and validation sheets get
an offset measured on the sheet from the baseline's dark candidates
(out/candidates/<sheet>/candidates.csv); test sheets keep the frozen offset.

With config/model_v2.yaml (protocol 2), only the test sheets are prepared; the other sheets
are as protocol 1 left them. The test sheets keep the frozen offset. Their offset is also
measured from their candidates and logged in prepared.json, and changes nothing.

Usage:
    python pipeline/05_prepare_sheets.py --config config/model.yaml
    python pipeline/05_prepare_sheets.py --config config/model_v2.yaml
"""

import argparse
import json
from pathlib import Path

import yaml

from skanska_smavatten.evaluation import measure_offset
from skanska_smavatten.reference import load_points
from skanska_smavatten.sheets import SheetData, candidate_positions, prepare_sheet, save_sheet


def log_entry(data: SheetData, role: str) -> dict:
    """The prepared.json entry of one sheet."""
    return {
        "role": role,
        "points": len(data.points),
        "offset_m": data.offset_m,
        "offset_measured": data.offset_measured,
        "mask_px": int(data.mask.sum()),
    }


def main() -> None:
    """Prepares the sheets the configuration calls for and writes one .npz per sheet and prepared.json."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config/model.yaml"))
    parser.add_argument("--tif-dir", type=Path, default=Path("data/lund1940/tif"))
    parser.add_argument("--points", type=Path, default=Path("data/reference/report2005_points.csv"))
    parser.add_argument("--candidates", type=Path, default=Path("out/candidates"))
    parser.add_argument("--out", type=Path, default=Path("data/prepared"))
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    log_path = args.out / "prepared.json"
    if "development_folds" in cfg["split"]:
        log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {}
        for sheet in cfg["split"]["test"]:
            cand = args.candidates / sheet / "candidates.csv"
            if not cand.exists():
                parser.error(f"{cand} is missing; run pipeline/03_baseline.py on the test sheets first")
            data = prepare_sheet(sheet, args.tif_dir, args.points, None)
            save_sheet(data, args.out / f"{sheet}.npz")
            raw = load_points(args.points, sheet, "1940", apply_offset=False)
            measured, pairs = measure_offset(raw, candidate_positions(cand))
            log[sheet] = {
                **log_entry(data, "test, protocol 2"),
                "offset_measured_not_applied_m": list(measured) if measured is not None else None,
                "offset_measured_pairs": pairs,
            }
            print(sheet, log[sheet])
    else:
        log = {}
        for role in ("train", "validation", "test"):
            for sheet in cfg["split"][role]:
                cand = None if role == "test" else args.candidates / sheet / "candidates.csv"
                data = prepare_sheet(sheet, args.tif_dir, args.points, cand)
                save_sheet(data, args.out / f"{sheet}.npz")
                log[sheet] = log_entry(data, role)
                print(sheet, log[sheet])
    log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
