"""Compares baseline detections on economic map sheets with the reference of Andersson et al. (2005).

Usage:
    python pipeline/04_evaluate.py 2D9h 3D4g 3D6i
"""

import argparse
from pathlib import Path

from skanska_smavatten.evaluation import evaluate


def main() -> None:
    """Evaluates each sheet given on the command line and writes evaluation.json next to its baseline output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sheets", nargs="+")
    parser.add_argument("--baseline-dir", type=Path, default=Path("out/baseline"))
    parser.add_argument("--points", type=Path, default=Path("data/reference/report2005_points.csv"))
    parser.add_argument("--table", type=Path, default=Path("config/reference_a3.csv"))
    parser.add_argument("--epoch", default="1940")
    args = parser.parse_args()
    for sheet in args.sheets:
        result = evaluate(sheet, args.baseline_dir, args.points, args.table, args.epoch)
        (args.baseline_dir / sheet / "evaluation.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
        print(result.model_dump_json())


if __name__ == "__main__":
    main()
