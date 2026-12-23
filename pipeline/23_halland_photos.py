"""Reads Lantmäteriet's orthophotos from 1995 and 1996 over the 73 map sheets counted in Halland.

This prepares the test in Halland of docs/model_protocol_v3.md. The sheets are those of
config/halland_counts.csv, and the years, pixel size and resampling are in config/model_v3.yaml.
For each sheet the step:

- picks the sheet's orthophoto and its neighbours' from Lantmäteriet's STAC API for images;
- reads the sheet's own file and the neighbours' strips under the margin, and keeps them as one
  window in RT90 (data/halland/source/<sheet>.tif);
- marks large areas of grey level 0 as missing photograph;
- resamples the window to a 1 m SWEREF 99 TM grid and writes data/halland/prepared/<sheet>.npz,
  without report points, since the county's report gives no positions;
- checks the file's extent, pixel size and grey level spread, and logs the covered share of the
  sheet. Part of a sheet on the coast may lack photograph over the sea.

A window that is already on disk is not read again. data/halland/photographs.json logs the files,
years and checks. A failed check stops the step. No photograph is shown.

Reading needs a Geotorget login with access to Ortofoto Nedladdning: LM_USER and LM_PASSWORD in
.env or in the environment. Expected download: about 1.7 GB.

Usage:
    python pipeline/23_halland_photos.py
    python pipeline/23_halland_photos.py --sheets 4C2g 6B0g
"""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

from skanska_smavatten.later_photos import metre_grid, onto_grid, sheet_window, without_blank_areas
from skanska_smavatten.sheets import SheetData, save_sheet, sheet_mask


def prepare(code: str, photo: dict, blank_area_m2: float, out: Path, env_file: Path) -> dict:
    """Reads, resamples and writes one sheet's photograph.

    Args:
        code: Economic map sheet code.
        photo: The entry photographs under halland_test in the configuration, with the sheet's own_year.
        blank_area_m2: Smallest connected area of grey level 0 that counts as missing photograph.
        out: Output directory.
        env_file: File with the login.

    Returns:
        The sheet's log entry.
    """
    shape, transform = metre_grid(code)
    window, tags = sheet_window(out / "source" / f"{code}.tif", code, shape, transform, photo, env_file)
    photographed = without_blank_areas(window, blank_area_m2)
    grey, _ = onto_grid(photographed, shape, transform, photo["resampling"])
    whole = sheet_mask(code, shape, transform)
    mask = whole & (grey > 0)
    save_sheet(SheetData(code, grey, mask, transform, np.zeros((0, 2)), (0.0, 0.0), False), out / "prepared" / f"{code}.npz")
    return {
        "items": list(window.items),
        "years": [int(year) for year in tags["years"].split(",")],
        "share_of_sheet": float(mask.sum() / whole.sum()),
        "grey_mean": float(grey[mask].mean()) if mask.any() else 0.0,
        "grey_sd": float(grey[mask].std()) if mask.any() else 0.0,
        "blank_pixels": int((window.covered & ~photographed.covered).sum()),
    }


def main() -> None:
    """Reads and prepares every requested sheet, a few at a time."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config/model_v3.yaml"))
    parser.add_argument("--sheets", nargs="*", help="sheet codes (default every counted sheet)")
    parser.add_argument("--out", type=Path, default=Path("data/halland"))
    parser.add_argument("--env", type=Path, default=Path(".env"), help="file with LM_USER and LM_PASSWORD")
    parser.add_argument("--workers", type=int, default=3, help="sheets read at the same time")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    later = yaml.safe_load(Path(cfg["later_photos_config"]).read_text(encoding="utf-8"))
    photo, year = cfg["halland_test"]["photographs"], cfg["halland_test"]["flight_year"]
    with Path(cfg["halland_test"]["counts"]).open(encoding="utf-8") as fh:
        counted = [row["sheet"] for row in csv.DictReader(fh)]
    if len(counted) != photo["sheets"]:
        raise SystemExit(f"{cfg['halland_test']['counts']} has {len(counted)} sheets, the configuration {photo['sheets']}")
    unknown = sorted(set(args.sheets or []) - set(counted))
    if unknown:
        parser.error(f"the county did not count {unknown}")

    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "photographs.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {}
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = {
            pool.submit(
                prepare,
                code,
                photo | {"own_year": year.get(code, year["default"])},
                later["blank_area_m2"],
                args.out,
                args.env,
            ): code
            for code in args.sheets or counted
        }
        for job in as_completed(jobs):
            code = jobs[job]
            log[code] = job.result()
            log_path.write_text(json.dumps(dict(sorted(log.items())), indent=2), encoding="utf-8")
            entry = log[code]
            print(
                f"{code} {entry['years'][0]}: covers {entry['share_of_sheet']:.1%} of the sheet,"
                f" grey levels {entry['grey_mean']:.0f}, sd {entry['grey_sd']:.0f}",
                flush=True,
            )
    flat = [code for code, entry in log.items() if entry["grey_sd"] < later["checks"]["min_grey_sd"]]
    if flat:
        raise SystemExit(f"the grey levels vary too little on {flat}; see {log_path.as_posix()}")


if __name__ == "__main__":
    main()
