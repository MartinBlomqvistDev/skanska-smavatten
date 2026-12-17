"""Extracts small-water positions per epoch from figure A.1 of Länsstyrelsen i Skåne (2005).

Usage:
    python pipeline/02_extract_reference.py report.pdf --out data/reference
"""

import argparse
from collections import Counter
from pathlib import Path

from skanska_smavatten.reference import extract, write_points


def main() -> None:
    """Extracts the reference points from the PDF, writes them as CSV and prints the count per sheet and epoch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/reference"))
    args = parser.parse_args()
    rows = extract(args.pdf)
    write_points(rows, args.out / "report2005_points.csv")
    for (sheet, epoch), n in sorted(Counter((r["sheet"], r["epoch"]) for r in rows).items()):
        print(sheet, epoch, n)


if __name__ == "__main__":
    main()
