"""Runs the rule-based baseline on economic map sheets.

Writes, per sheet, every candidate with its features (candidates.csv), the accepted detections
(detections.geojson), a summary per size class (summary.json) and optional contact sheets.

With --model-config, the training and validation sheets of that model configuration are added.
Their candidates are what pipeline/05_prepare_sheets.py measures each sheet's offset against.

Usage:
    python pipeline/03_baseline.py 2D9h 3D4g 3D6i --chips 60
    python pipeline/03_baseline.py --model-config config/model.yaml --out out/candidates
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from skanska_smavatten.baseline import MARGIN_M, BaselineConfig, Candidate, detect, size_class, write_chips
from skanska_smavatten.geo import sheet_bbox_sweref
from skanska_smavatten.imagery import load_window
from skanska_smavatten.sheets import split_sheets


def run_sheet(sheet: str, cfg: BaselineConfig, args: argparse.Namespace) -> None:
    """Runs the baseline on one sheet and writes its outputs under args.out / sheet.

    Args:
        sheet: Economic map sheet code.
        cfg: Baseline parameters.
        args: Parsed command line, for the image directory, output directory, chips and seed.
    """
    out = args.out / sheet
    out.mkdir(parents=True, exist_ok=True)

    img, transform = load_window(args.tif_dir, sheet_bbox_sweref(sheet, margin_m=MARGIN_M))
    candidates, labels, noise = detect(img, transform, sheet, cfg)
    inside = [c for c in candidates if c.inside_sheet]
    accepted = [c for c in inside if c.accepted]

    with (out / "candidates.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(Candidate.model_fields))
        writer.writeheader()
        for c in inside:
            writer.writerow(c.model_dump())

    features = [
        {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [c.easting, c.northing]},
            "properties": c.model_dump(exclude={"easting", "northing"}),
        }
        for c in accepted
    ]
    (out / "detections.geojson").write_text(
        json.dumps(
            {"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": "EPSG:3006"}}, "features": features}
        ),
        encoding="utf-8",
    )

    by_class: dict[str, list[float]] = {}
    for c in accepted:
        by_class.setdefault(size_class(c.area_m2), []).append(c.area_m2)
    summary = {
        "sheet": sheet,
        "config": cfg.model_dump(),
        "noise_sigma": noise,
        "candidates_inside": len(inside),
        "accepted": len(accepted),
        "accepted_area_m2": round(sum(c.area_m2 for c in accepted)),
        "by_size_class": {k: {"count": len(v), "area_m2": round(sum(v))} for k, v in sorted(by_class.items())},
        "rejections": {},
    }
    for c in inside:
        for reason in filter(None, c.reasons.split(";")):
            summary["rejections"][reason] = summary["rejections"].get(reason, 0) + 1
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                k: summary[k]
                for k in ("sheet", "candidates_inside", "accepted", "accepted_area_m2", "by_size_class", "rejections")
            },
            ensure_ascii=False,
        )
    )

    if args.chips:
        rng = np.random.default_rng(args.seed)
        acc = sorted(accepted, key=lambda c: -c.area_m2)[: args.chips]
        write_chips(out / "chips_accepted.png", img, transform, labels, acc, size=120, per_row=8)
        near = [c for c in inside if not c.accepted and c.area_m2 >= cfg.min_area_m2 and len(c.reasons.split(";")) == 1]
        pick = rng.choice(len(near), size=min(args.chips, len(near)), replace=False) if near else []
        write_chips(out / "chips_near_miss.png", img, transform, labels, [near[i] for i in pick])


def main() -> None:
    """Runs the baseline on every requested sheet."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sheets", nargs="*")
    parser.add_argument(
        "--model-config", type=Path, help="add the training and validation sheets of this model configuration"
    )
    parser.add_argument("--config", type=Path, default=Path("config/baseline.yaml"))
    parser.add_argument("--tif-dir", type=Path, default=Path("data/lund1940/tif"))
    parser.add_argument("--out", type=Path, default=Path("out/baseline"))
    parser.add_argument("--chips", type=int, default=0, help="chips per contact sheet, 0 for none")
    parser.add_argument("--seed", type=int, default=20261211)
    args = parser.parse_args()
    sheets = list(args.sheets)
    if args.model_config:
        sheets += split_sheets(args.model_config, ("train", "validation"))
    if not sheets:
        parser.error("give sheet codes or --model-config")
    cfg = BaselineConfig(**yaml.safe_load(args.config.read_text(encoding="utf-8")))
    for sheet in dict.fromkeys(sheets):
        run_sheet(sheet, cfg, args)


if __name__ == "__main__":
    main()
