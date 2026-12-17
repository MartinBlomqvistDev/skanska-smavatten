"""Measures each sheet's forest share today in the land cover layer of Lantmäteriet's Topografi 10.

For every sheet in the configuration, the forest polygons of the mark layer (Barr- och blandskog
and Lövskog) are burnt into the prepared sheet's 1 m grid. The forest share is the forest pixels
inside the sheet mask divided by all pixels of the mask. Writes a CSV with the columns sheet and
forest_share, which pipeline/09_cross_validate.py reads with --forest, and prints the mean share
per role in the configuration.

Usage:
    python pipeline/12_forest_share.py --config config/model_v2.yaml
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import yaml

from skanska_smavatten.landcover import forest_polygons, forest_share, raster_bounds
from skanska_smavatten.sheets import load_sheet, split_sheets


def main() -> None:
    """Writes the forest share of every sheet in the configuration."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config/model_v2.yaml"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--gpkg", type=Path, default=Path("data/topografi10/mark/mark_ln12.gpkg"))
    parser.add_argument("--out", type=Path, default=Path("out/forest_share.csv"))
    args = parser.parse_args()
    if not args.gpkg.exists():
        parser.error(f"{args.gpkg} is missing; it is the mark layer of Topografi 10 Nedladdning, vektor")

    shares = {}
    for code in split_sheets(args.config):
        data = load_sheet(args.prepared / f"{code}.npz")
        shares[code] = forest_share(data, forest_polygons(args.gpkg, raster_bounds(data)))
        print(f"{code} {100 * shares[code]:.1f} %", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["sheet", "forest_share"])
        writer.writerows((code, round(share, 4)) for code, share in shares.items())

    split = yaml.safe_load(args.config.read_text(encoding="utf-8"))["split"]
    for role in split:
        codes = split_sheets(args.config, (role,))
        print(f"{role}: mean {100 * np.mean([shares[c] for c in codes]):.1f} % over {len(codes)} sheets")
    print(f"wrote {args.out.as_posix()}")


if __name__ == "__main__":
    main()
