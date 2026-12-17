"""Extracts small-water positions per epoch from figure A.1 of Länsstyrelsen i Skåne (2005).

Prints the count per sheet and epoch beside table A.3, and how many sheets equal the table in
all three epochs.

Usage:
    python pipeline/02_extract_reference.py report.pdf --out data/reference
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

from skanska_smavatten.reference import extract, write_points


def main() -> None:
    """Extracts the reference points from the PDF, writes them as CSV and compares the counts with table A.3."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/reference"))
    parser.add_argument("--table", type=Path, default=Path("config/reference_a3.csv"))
    args = parser.parse_args()
    rows = extract(args.pdf)
    write_points(rows, args.out / "report2005_points.csv")
    counts = Counter((r["sheet"], r["epoch"]) for r in rows)
    with args.table.open(encoding="utf-8") as fh:
        table = {(r["sheet"], r["epoch"]): int(r["count"]) for r in csv.DictReader(fh)}
    print("sheet epoch extracted table_a3")
    for key in sorted(table):
        print(*key, counts[key], table[key])
    sheets = sorted({sheet for sheet, _ in table})
    equal = [s for s in sheets if all(counts[(s, e)] == table[(s, e)] for e in ("1940", "1980", "2000"))]
    found = {sheet for sheet, _ in counts}
    print(f"{len(found)} of {len(sheets)} sheets found; {len(equal)} equal table A.3 in all three epochs")


if __name__ == "__main__":
    main()
