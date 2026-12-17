"""Compares baseline detections on one sheet with Länsstyrelsen i Skåne's 2005 reference.

Usage:
    python pipeline/04_evaluate.py 2D9h
"""

import argparse
from pathlib import Path

from skanska_smavatten.evaluation import evaluate


def main() -> None:
    """Evaluates the sheet given on the command line and writes evaluation.json next to its baseline output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sheet")
    parser.add_argument("--baseline-dir", type=Path, default=Path("out/baseline"))
    parser.add_argument("--points", type=Path, default=Path("data/reference/report2005_points.csv"))
    parser.add_argument("--table", type=Path, default=Path("config/reference_a3.csv"))
    parser.add_argument("--epoch", default="1940")
    args = parser.parse_args()
    result = evaluate(args.sheet, args.baseline_dir, args.points, args.table, args.epoch)
    (args.baseline_dir / args.sheet / "evaluation.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
    print(result.model_dump_json())


if __name__ == "__main__":
    main()
