"""Reads Lantmäteriet's later orthophotos of the report's sheets and puts them on the 1940s photographs' grids.

This prepares the test in docs/later_photos_protocol.md, with the fixed values in
config/later_photos.yaml. The step first measures the shift from the report's printed points to
today's water again and stops if it differs from the configuration. For each period and sheet
it then:

- picks the sheet's orthophoto and its neighbours' from Lantmäteriet's STAC API for images;
- reads the sheet's own file and the neighbours' strips under the margin, and keeps them as one
  window in RT90 (data/later_photos/source/<period>/<sheet>.tif);
- marks large areas of grey level 0 as missing photograph;
- resamples the window onto the grid of data/prepared/<sheet>.npz and writes
  data/later_photos/prepared/<period>/<sheet>.npz with the report's points of that period;
- checks the file's extent, pixel size, coverage and grey level spread.

A window that is already on disk is not read again. data/later_photos/<period>.json logs the files,
years and checks. A failed check stops the step. No photograph is shown.

Reading needs a Geotorget login with access to Ortofoto Nedladdning: LM_USER and LM_PASSWORD in
.env or in the environment. Expected download: about 1.1 GB for the 2000s and 1.9 GB for the 1980s.

Usage:
    python pipeline/20_later_photos.py --config config/later_photos.yaml
    python pipeline/20_later_photos.py --period 2000 --sheets 2C1e
"""

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
import yaml

from skanska_smavatten.geo import sheet_bbox_sweref
from skanska_smavatten.landcover import water_polygons
from skanska_smavatten.later_photos import (
    COLLECTIONS,
    SourceWindow,
    flight_year,
    later_sheet,
    load_window_file,
    onto_grid,
    photo_faults,
    photo_items,
    print_offset,
    read_window,
    rt90_window,
    save_window,
    without_blank_areas,
)
from skanska_smavatten.orthophoto import STAC_URL
from skanska_smavatten.reference import load_points
from skanska_smavatten.relief import gdal_options, grid_bounds, read_credentials, search_features
from skanska_smavatten.sheets import SheetData, load_sheet, save_sheet, split_sheets

WATER_MARGIN_M = 200  # water around a sheet that its printed points may lie on


def check_offsets(cfg: dict, sheets: list[str], points_csv: Path, water_gpkg: Path) -> dict:
    """Measures every period's print offset on the given sheets and compares it with the configuration.

    Returns:
        The measured shift, number of pairs and median distance per period.

    Raises:
        SystemExit: If a shift differs from print_offset_m by more than the tolerance.
    """
    rule = cfg["offset_measurement"]
    water = {}
    for code in sheets:
        surfaces = water_polygons(water_gpkg, sheet_bbox_sweref(code, WATER_MARGIN_M))
        centroids = [(p.centroid.x, p.centroid.y) for p in surfaces if p.area <= rule["max_water_area_m2"]]
        water[code] = np.array(centroids).reshape(-1, 2)
    measured = {}
    for epoch, fixed in cfg["print_offset_m"].items():
        pairs = [(load_points(points_csv, code, epoch, apply_offset=False), water[code]) for code in sheets]
        offset, n, distance = print_offset(pairs, rule["pair_radius_m"])
        if np.abs(np.array(offset) - fixed).max() > rule["tolerance_m"]:
            raise SystemExit(f"the {epoch}s points shift by {offset}; the configuration has {fixed}")
        measured[epoch] = {"offset_m": offset, "pairs": n, "median_distance_m": distance}
        print(f"{epoch}s points: {offset[0]:+.1f} m east, {offset[1]:+.1f} m north, {n} pairs", flush=True)
    return measured


def source_window(path: Path, photo_1940: SheetData, photo: dict, env_file: Path) -> tuple[SourceWindow, dict[str, str]]:
    """The orthophotos over one sheet, from disk or read from Lantmäteriet and written there first.

    Args:
        path: Where the window is kept.
        photo_1940: The sheet as prepared from the 1940s photograph.
        photo: The period's entry under photographs in the configuration.
        env_file: File with the login.

    Returns:
        The window and its text tags.
    """
    if not path.exists():
        shape, transform = photo_1940.image.shape, photo_1940.transform
        features = search_features(grid_bounds(shape, transform), STAC_URL, COLLECTIONS)
        items = photo_items(features, photo_1940.sheet, photo["first_year"], photo["last_year"])
        hrefs = {item["id"]: item["assets"]["data"]["href"] for item in items}
        with rasterio.Env(**gdal_options(*read_credentials(env_file))):
            window = read_window(hrefs, photo_1940.sheet, rt90_window(shape, transform), photo["pixel_m"])
        years = {item["id"]: str(flight_year(item)) for item in items}
        save_window(path, window, {"years": ",".join(years[i] for i in window.items)})
    return load_window_file(path)


def main() -> None:
    """Reads, resamples and checks the later orthophotos of every requested sheet."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config/later_photos.yaml"))
    parser.add_argument("--period", choices=("2000", "1980"), help="default both")
    parser.add_argument("--sheets", nargs="*", help="sheet codes (default every sheet of the period)")
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--points", type=Path, default=Path("data/reference/report2005_points.csv"))
    parser.add_argument("--water", type=Path, default=Path("data/topografi10/mark/mark_ln12.gpkg"))
    parser.add_argument("--out", type=Path, default=Path("data/later_photos"))
    parser.add_argument("--env", type=Path, default=Path(".env"), help="file with LM_USER and LM_PASSWORD")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_config = Path(cfg["model_config"])
    offsets = check_offsets(cfg, split_sheets(model_config, ("development_folds",)), args.points, args.water)

    limits = cfg["checks"]
    for period in [args.period] if args.period else cfg["photographs"]:
        photo = cfg["photographs"][period]
        log_path = args.out / f"{period}.json"
        log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {"sheets": {}}
        log["print_offsets"] = offsets
        sheets = [code for code in split_sheets(model_config) if code[:2] not in photo.get("missing_squares", [])]
        if len(sheets) != photo["sheets"]:
            raise SystemExit(f"the configuration gives {photo['sheets']} sheets for the {period}s, not {len(sheets)}")
        for code in args.sheets or sheets:
            photo_1940 = load_sheet(args.prepared / f"{code}.npz")
            window, tags = source_window(args.out / "source" / period / f"{code}.tif", photo_1940, photo, args.env)
            photographed = without_blank_areas(window, cfg["blank_area_m2"])
            grey, _ = onto_grid(photographed, photo_1940.image.shape, photo_1940.transform, photo["resampling"])
            printed = load_points(args.points, code, period, apply_offset=False)
            later = later_sheet(photo_1940, grey, printed, cfg["print_offset_m"][period])
            entry = {"items": list(window.items), "years": [int(y) for y in tags["years"].split(",")]}
            entry |= photo_faults(photo_1940, later, limits["min_share_of_1940s_cover"], limits["min_grey_sd"])
            entry["zero_pixels"] = int((photographed.covered & (window.photo == 0)).sum())
            entry["blank_pixels"] = int((window.covered & ~photographed.covered).sum())
            log["sheets"][code] = entry
            args.out.mkdir(parents=True, exist_ok=True)
            log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")
            if entry["faults"]:
                raise SystemExit(f"{period}s, {code}: failed {', '.join(entry['faults'])}; see {log_path.as_posix()}")
            save_sheet(later, args.out / "prepared" / period / f"{code}.npz")
            print(
                f"{period}s {code} {entry['years'][0]}: covers {entry['share_of_1940s_cover']:.1%} of the 1940s"
                f" photograph, grey levels {entry['grey_mean']:.0f}, sd {entry['grey_sd']:.0f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
