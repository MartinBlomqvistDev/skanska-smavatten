"""Downloads Lund University's 1940s aerial photo tiles that cover given economic map sheets.

Existing files are skipped; one request at a time. With --config, every sheet in the model
configuration's split is included: 59 tiles, about 5.6 GB of archives, for the 26 sheets of
config/model.yaml, and 64 tiles for the 30 sheets of config/model_v2.yaml.

Usage:
    python pipeline/01_fetch_imagery.py 2D9h 3D4g 3D6i --out data/lund1940
    python pipeline/01_fetch_imagery.py --config config/model_v2.yaml
"""

import argparse
from pathlib import Path

from skanska_smavatten.imagery import download_tiles, fetch_grid, tiles_for_sheets
from skanska_smavatten.sheets import split_sheets


def main() -> None:
    """Downloads the tiles for the requested sheets and prints each archive's size."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sheets", nargs="*")
    parser.add_argument("--config", type=Path, help="add every sheet in this model configuration's split")
    parser.add_argument("--out", type=Path, default=Path("data/lund1940"))
    args = parser.parse_args()
    sheets = list(args.sheets)
    if args.config:
        sheets += split_sheets(args.config)
    if not sheets:
        parser.error("give sheet codes or --config")
    for path in download_tiles(tiles_for_sheets(fetch_grid(), list(dict.fromkeys(sheets))), args.out):
        print(path.stem, path.stat().st_size)


if __name__ == "__main__":
    main()
