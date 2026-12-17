"""Prepares every sheet for the model: mosaic, sheet mask and reference points with their offset.

Training and validation sheets get an offset measured on the sheet from the baseline's dark
candidates (out/candidates/<sheet>/candidates.csv); test sheets keep the frozen offset.

Usage:
    python pipeline/05_prepare_sheets.py --config config/model.yaml
"""

import argparse
import json
from pathlib import Path

import yaml

from skanska_smavatten.sheets import prepare_sheet, save_sheet


def main() -> None:
    """Prepares every sheet in the configured split and writes one .npz per sheet and prepared.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/model.yaml"))
    parser.add_argument("--tif-dir", type=Path, default=Path("data/lund1940/tif"))
    parser.add_argument("--points", type=Path, default=Path("data/reference/report2005_points.csv"))
    parser.add_argument("--candidates", type=Path, default=Path("out/candidates"))
    parser.add_argument("--out", type=Path, default=Path("data/prepared"))
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    log = {}
    for role in ("train", "validation", "test"):
        for sheet in cfg["split"][role]:
            cand = None if role == "test" else args.candidates / sheet / "candidates.csv"
            data = prepare_sheet(sheet, args.tif_dir, args.points, cand)
            save_sheet(data, args.out / f"{sheet}.npz")
            log[sheet] = {
                "role": role,
                "points": len(data.points),
                "offset_m": data.offset_m,
                "offset_measured": data.offset_measured,
                "mask_px": int(data.mask.sum()),
            }
            print(sheet, log[sheet])
    (args.out / "prepared.json").write_text(json.dumps(log, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
