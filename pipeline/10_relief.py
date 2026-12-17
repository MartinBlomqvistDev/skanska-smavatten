"""Reads Lantmäteriet's terrain model over each prepared sheet and writes its local relief band.

This is the second input band of protocol 2, variant B (docs/model_protocol_v2.md). For each
sheet, the dtm-cog tiles covering the sheet's image grid are found in Lantmäteriet's STAC API
for height data, and only the window over the grid is read from each file. The elevation is
resampled bilinearly onto the grid of data/prepared/<sheet>.npz and high-pass filtered: the
elevation minus a Gaussian-smoothed copy of sigma relief.smoothing_sigma_m. Pixels without
terrain data, such as the sea, are left out of the smoothing and marked invalid. One
data/relief/<sheet>.npz is written per sheet, and relief.json logs the tiles read and the
share of the sheet mask with data. A sheet is skipped when both its .npz and its entry in
relief.json exist; the entry is written after the file, so a sheet whose run was cut short is
read again.

Reading needs a Geotorget login with access to Markhöjdmodell Nedladdning: LM_USER and
LM_PASSWORD in .env or in the environment.

Expected download, estimated from the tiles' file sizes and 512-pixel blocks: about 70 MB per
sheet, 1.6 GB for the 23 development sheets and 2.0 GB for all 30 sheets.

Usage:
    python pipeline/10_relief.py --config config/model_v2.yaml
    python pipeline/10_relief.py 2D0f 3C4g
"""

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
import yaml

from skanska_smavatten.relief import ReliefData, gdal_options, read_credentials, relief_for_grid, save_relief
from skanska_smavatten.sheets import load_sheet, split_sheets


def main() -> None:
    """Writes the relief band of every requested sheet that does not have one yet."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sheets", nargs="*", help="sheet codes; default every sheet in --config")
    parser.add_argument("--config", type=Path, default=Path("config/model_v2.yaml"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--out", type=Path, default=Path("data/relief"))
    parser.add_argument("--env", type=Path, default=Path(".env"), help="file with LM_USER and LM_PASSWORD")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))["relief"]
    if cfg["resampling"] != "bilinear":
        parser.error(f"resampling is {cfg['resampling']!r}; only bilinear is implemented")
    sigma_m = float(cfg["smoothing_sigma_m"])
    sheets = args.sheets or split_sheets(args.config)
    log_path = args.out / "relief.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {}

    user, password = read_credentials(args.env)
    with rasterio.Env(**gdal_options(user, password)):
        for sheet in sheets:
            out = args.out / f"{sheet}.npz"
            if out.exists() and sheet in log:
                print(sheet, "done already, skipped", flush=True)
                continue
            s = load_sheet(args.prepared / f"{sheet}.npz")
            relief, valid, items = relief_for_grid(s.image.shape, s.transform, sigma_m)
            save_relief(ReliefData(sheet, relief, valid, s.transform, sigma_m, items), out)
            inside = relief[s.mask & valid]
            log[sheet] = {
                "items": list(items),
                "sigma_m": sigma_m,
                "valid_share_of_mask": round(float((s.mask & valid).sum() / s.mask.sum()), 4),
                "relief_percentiles_m": dict(
                    zip(("p1", "p50", "p99"), np.round(np.percentile(inside, [1, 50, 99]), 3).tolist(), strict=True)
                )
                if len(inside)
                else None,
            }
            print(sheet, json.dumps(log[sheet]), flush=True)
            partial = log_path.with_name(log_path.name + ".partial")
            partial.write_text(json.dumps(log, indent=2), encoding="utf-8")
            partial.replace(log_path)


if __name__ == "__main__":
    main()
