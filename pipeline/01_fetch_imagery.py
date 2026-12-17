"""Downloads Lund University's 1940s aerial photo tiles that cover given economic map sheets.

Existing files are skipped; one request at a time.

Usage:
    python pipeline/01_fetch_imagery.py 2D9h 3D4g 3D6i --out data/lund1940
"""

import argparse
from pathlib import Path

from skanska_smavatten.imagery import download_tiles, fetch_grid, tiles_for_sheets


def main() -> None:
    """Downloads the tiles for the sheets given on the command line and prints each archive's size."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sheets", nargs="+")
    parser.add_argument("--out", type=Path, default=Path("data/lund1940"))
    args = parser.parse_args()
    for path in download_tiles(tiles_for_sheets(fetch_grid(), args.sheets), args.out):
        print(path.stem, path.stat().st_size)


if __name__ == "__main__":
    main()
