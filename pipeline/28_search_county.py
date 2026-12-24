"""Searches the 1940s photographs of all of Skåne for small waters, sheet by sheet.

A place is a peak above the threshold in the mean heatmap of the six final models of protocol 3
(A and C, three seeds each). On the 23 development sheets the mean is taken over the held-out
heatmaps of the cross-validation, since the final models were trained there. The threshold, the
smallest distance between two places and the list of sheets are in config/county_map.yaml.

Writes out/county_map/sheets/<sheet>.json with the places and the photographed share of each
sheet, and out/county_map/searched.json when every sheet is done. A stopped run continues with
the sheets that are left. Exit code 3 means that it stopped at --until.

Usage:
    python pipeline/28_search_county.py --until 06:50
    python pipeline/28_search_county.py --sheets 2C0h
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

from skanska_smavatten.comparison import final_model, final_run_directory, period_runs
from skanska_smavatten.county_map import MeanOfModels, positions, read_sheets
from skanska_smavatten.crossval import out_of_fold_heatmaps
from skanska_smavatten.geo import sheet_bbox_sweref
from skanska_smavatten.imagery import load_window
from skanska_smavatten.model import UNet, find_peaks, predict_sheet
from skanska_smavatten.sheets import MARGIN_M, SheetData, sheet_mask
from skanska_smavatten.training import deadline, environment, resolve_device


def load_final_models(cfg: dict, base: dict, args: argparse.Namespace, device: torch.device) -> MeanOfModels:
    """The six final models as one network on the device."""
    networks = []
    for name, root in (("A", args.model_a), ("C", args.model_c)):
        for seed in cfg["seeds"]:
            weights = final_model(final_run_directory(root, name, seed, base["seed"]), name, base, seed)
            network = UNet(base["base_width"])
            network.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            networks.append(network)
    return MeanOfModels(networks).to(device).eval()


def held_out_heatmaps(cfg: dict, base: dict, args: argparse.Namespace) -> dict[str, list[Path]]:
    """The six held-out 1940s heatmaps of every development sheet."""
    found: dict[str, list[Path]] = {code: [] for fold in base["split"]["development_folds"] for code in fold}
    for seed in cfg["seeds"]:
        root = args.model_a if seed == base["seed"] else args.model_a / "seeds" / str(seed)
        for code, path in out_of_fold_heatmaps(root / "A", base | {"seed": seed})[0].items():
            found[code].append(path)
        for run in period_runs(args.model_c / "C", base, seed, cfg["models"]["C"]["periods"]):
            folder = args.model_c / "C" / str(seed) / f"fold{run['fold']}" / "heat" / "1940"
            for code in run["held_out_photographs"]["1940"]:
                found[code].append(folder / f"{code}.npz")
    short = [code for code, paths in found.items() if len(paths) != 2 * len(cfg["seeds"])]
    if short:
        raise SystemExit(f"held-out heatmaps are missing for {short}")
    return found


def main() -> int:
    """Searches the sheets that are left and returns the exit code."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config/county_map.yaml"))
    parser.add_argument("--tif-dir", type=Path, default=Path("data/lund1940/tif"))
    parser.add_argument("--model-a", type=Path, default=Path("out/model2"), help="model A's runs")
    parser.add_argument("--model-c", type=Path, default=Path("out/model3"), help="model C's runs")
    parser.add_argument("--out", type=Path, default=Path("out/county_map"))
    parser.add_argument("--sheets", nargs="*", help="sheet codes (default every sheet with land in Skåne)")
    parser.add_argument("--until", metavar="HH:MM", help="start no sheet after this local time")
    parser.add_argument("--device", choices=["cpu", "mps"], help="overrides the device in the configuration")
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cfg = yaml.safe_load(Path(settings["model_config"]).read_text(encoding="utf-8"))
    base = yaml.safe_load(Path(cfg["base_config"]).read_text(encoding="utf-8"))
    until = deadline(args.until) if args.until else None
    device = resolve_device(args.device or base["device"])
    every_sheet = list(read_sheets(Path(settings["sheets"])))
    network, held_out = load_final_models(cfg, base, args, device), held_out_heatmaps(cfg, base, args)
    folder = args.out / "sheets"
    folder.mkdir(parents=True, exist_ok=True)

    for code in args.sheets or every_sheet:
        path = folder / f"{code}.json"
        if path.exists():
            continue
        if until is not None and datetime.now() >= until:
            print(f"stopped before {code}")
            return 3
        start = time.time()
        image, transform = load_window(args.tif_dir, sheet_bbox_sweref(code, margin_m=MARGIN_M))
        whole = sheet_mask(code, image.shape, transform)
        mask = whole & (image > 0)
        peaks = np.zeros((0, 3), dtype=np.float32)
        if mask.any():
            if code in held_out:
                heat = np.mean([np.load(p)["heat"].astype(np.float32) for p in held_out[code]], axis=0)
            else:
                data = SheetData(code, image, mask, transform, np.zeros((0, 2)), (0.0, 0.0), False)
                heat = predict_sheet(network, data)
            peaks = find_peaks(heat, mask, settings["threshold"], settings["min_distance_m"])
        places = [
            {"easting": float(e), "northing": float(n), "score": round(float(s), 4)}
            for (e, n), s in zip(positions(peaks, transform), peaks[:, 2], strict=True)
        ]
        entry = {
            "sheet": code,
            "models": "held out" if code in held_out else "final",
            "photographed_share": float(mask.sum() / whole.sum()),
            "places": places,
        }
        part = path.with_suffix(".part")
        part.write_text(json.dumps(entry), encoding="utf-8")
        part.replace(path)
        print(f"{code}: {len(places)} places, {time.time() - start:.1f} s", flush=True)

    left = [code for code in every_sheet if not (folder / f"{code}.json").exists()]
    if not left:
        done = {"config": args.config.as_posix(), "sheets": len(every_sheet), "run": environment(device)}
        (args.out / "searched.json").write_text(json.dumps(done, indent=2), encoding="utf-8", newline="\n")
        print(f"all {len(every_sheet)} sheets are searched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
