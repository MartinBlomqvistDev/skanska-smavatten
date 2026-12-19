"""Draws one window of a test sheet in the 1940s photograph and in today's orthophoto.

The window is chosen by a fixed rule, so that it is not picked by hand:

- windows of --window-m on a grid of --step-m over the test sheets of protocol 2, wholly
  inside the sheet mask;
- no building of Topografi 10 (byggnad or byggnadspunkt) touches the window;
- forest covers --min-forest to --max-forest of the window today, so it shows fields with a
  woodland edge;
- model 2 found at least one of the window's report points and missed at least one;
- of these, the window whose share of report points found is closest to model 2's pooled recall
  on the test sheets; a tie goes to the window with more report points, then to the first in
  sheet, row and column order.

Model 2's detections come from its test heatmap (pipeline/13_test.py) at the threshold of the
test, matched to the report points as in the test; the step stops unless every sheet gives the
test's detections and matches. The left panel shows the 1940s photograph with the report's
1940s points, found or missed, and the detections. The right panel shows today's orthophoto of
the same window with the same report points.

The orthophoto is read once from Lantmäteriet's STAC API and kept in data/orthophoto/, under a
name that holds the window and the pixel size. Reading it needs a Geotorget login with access to
Ortofoto Nedladdning, given as LM_USER and LM_PASSWORD in .env. Writes the PNG and
out/model2/then_and_now.json with the window and the counts.

Needs the figures dependency group: uv sync --group figures

Usage:
    python pipeline/14_then_and_now.py --config config/model_v2.yaml --out docs/img/then_and_now.png
"""

import argparse
import json
import math
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
import yaml  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from rasterio.features import rasterize  # noqa: E402

from skanska_smavatten.crop import choose_window, eligible_windows, in_window, windows_on_sheet  # noqa: E402
from skanska_smavatten.crossval import inside_mask  # noqa: E402
from skanska_smavatten.heldout import selected_model2  # noqa: E402
from skanska_smavatten.landcover import building_geometries, forest_polygons, raster_bounds  # noqa: E402
from skanska_smavatten.model import find_peaks, match_pairs  # noqa: E402
from skanska_smavatten.orthophoto import STAC_URL, colour_items, load_colour, read_colour, save_colour  # noqa: E402
from skanska_smavatten.relief import gdal_options, read_credentials, search_features  # noqa: E402
from skanska_smavatten.sheets import load_sheet  # noqa: E402

MODEL = "#f47230"
REPORT = "#257de0"
TEXT = "#191919"
MUTED = "#666666"
ORTHO_CREDIT = "Ortofoto Nedladdning, © Lantmäteriet, bearbetad, CC BY 4.0"


def main() -> None:
    """Chooses the window, reads the orthophoto if needed and draws the two panels."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config/model_v2.yaml"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--test-dir", type=Path, default=Path("out/model2/test"))
    parser.add_argument("--crossval", type=Path, default=Path("out/model2/crossval.json"))
    parser.add_argument("--mark", type=Path, default=Path("data/topografi10/mark/mark_ln12.gpkg"))
    parser.add_argument("--buildings", type=Path, default=Path("data/topografi10/byggnadsverk/byggnadsverk_ln12.gpkg"))
    parser.add_argument("--orthophoto-dir", type=Path, default=Path("data/orthophoto"))
    parser.add_argument("--env", type=Path, default=Path(".env"))
    parser.add_argument("--window-m", type=int, default=800)
    parser.add_argument("--step-m", type=int, default=250)
    parser.add_argument("--min-forest", type=float, default=0.05)
    parser.add_argument("--max-forest", type=float, default=0.5)
    parser.add_argument("--pixel-m", type=float, default=0.5, help="pixel size of the orthophoto window")
    parser.add_argument("--json", type=Path, default=Path("out/model2/then_and_now.json"))
    parser.add_argument("--out", type=Path, default=Path("docs/img/then_and_now.png"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    test = json.loads((args.test_dir / "test.json").read_text(encoding="utf-8"))
    threshold = float(test["methods"]["model2"]["threshold"])
    _, selected = selected_model2(json.loads(args.crossval.read_text(encoding="utf-8")))
    if not math.isclose(threshold, selected):
        raise SystemExit(f"test.json used threshold {threshold}, crossval.json selects {selected}")
    for key in ("match_radius_m", "min_peak_distance_m"):
        if test[key] != cfg[key]:
            raise SystemExit(f"{key} is {cfg[key]} in {args.config} but {test[key]} in test.json")
    published = test["test"]["methods"]["model2"]
    target = Fraction(published["summary"]["matched"], published["summary"]["references"])

    windows, by_sheet = [], {}
    for code in cfg["split"]["test"]:
        s = load_sheet(args.prepared / f"{code}.npz")
        if s.offset_measured:
            raise SystemExit(f"{code} was prepared with a measured offset; the protocol keeps the frozen offset")
        tr = s.transform
        if not (math.isclose(tr.a, 1.0, abs_tol=1e-6) and math.isclose(tr.e, -1.0, abs_tol=1e-6) and tr.b == tr.d == 0):
            raise SystemExit(f"{code} is not on a north-up 1 m grid; distances in metres would not be pixels")
        heat = np.load(args.test_dir / "heat" / "model2" / f"{code}.npz")["heat"].astype(np.float32)
        det = find_peaks(heat, s.mask, threshold, int(cfg["min_peak_distance_m"]))[:, :2]
        refs = s.points[inside_mask(s.points, s.mask)]
        det_idx, ref_idx = match_pairs(det, refs, cfg["match_radius_m"])  # 1 m pixels
        found = np.zeros(len(refs), dtype=bool)
        found[ref_idx] = True
        det_matched = np.zeros(len(det), dtype=bool)
        det_matched[det_idx] = True
        sheet_test = published["sheets"][code]
        if (len(det), len(refs), int(found.sum())) != (
            sheet_test["detections"],
            sheet_test["references"],
            sheet_test["matched"],
        ):
            raise SystemExit(f"{code} does not reproduce test.json: {len(det)}, {len(refs)}, {int(found.sum())}")
        bounds = raster_bounds(s)
        shapes = forest_polygons(args.mark, bounds)
        forest = rasterize(((p, 1) for p in shapes), out_shape=s.mask.shape, transform=s.transform, dtype="uint8")
        buildings = building_geometries(args.buildings, bounds)
        blocked = rasterize(
            ((g, 1) for g in buildings), out_shape=s.mask.shape, transform=s.transform, dtype="uint8", all_touched=True
        )
        windows += windows_on_sheet(
            code, s.mask, refs, found, forest.astype(bool), blocked.astype(bool), args.window_m, args.step_m
        )
        by_sheet[code] = (s, refs, found, det, det_matched)
    w = choose_window(windows, target, args.min_forest, args.max_forest)
    s, refs, found, det, det_matched = by_sheet[w.sheet]

    west, north = s.transform * (w.col, w.row)
    box = (west, north - w.size, west + w.size, north)
    ortho_path = args.orthophoto_dir / f"{w.sheet}_{w.row}_{w.col}_{w.size}_{args.pixel_m:g}m.tif"
    if not ortho_path.exists():
        items = colour_items(search_features(box, STAC_URL), box)
        with rasterio.Env(**gdal_options(*read_credentials(args.env))):
            rgb, ortho_tr = read_colour([i["assets"]["data"]["href"] for i in items], box, args.pixel_m)
        dates = sorted({i["properties"]["datetime"][:10] for i in items})
        save_colour(ortho_path, rgb, ortho_tr, {"items": ",".join(i["id"] for i in items), "dates": ",".join(dates)})
    rgb, ortho_tr, tags = load_colour(ortho_path)
    side = round(w.size / args.pixel_m)
    corner = math.isclose(ortho_tr.c, box[0], abs_tol=1e-6) and math.isclose(ortho_tr.f, box[3], abs_tol=1e-6)
    pixel = math.isclose(ortho_tr.a, args.pixel_m, abs_tol=1e-9) and math.isclose(-ortho_tr.e, args.pixel_m, abs_tol=1e-9)
    if not (corner and pixel and rgb.shape[:2] == (side, side)):
        raise SystemExit(f"{ortho_path} does not cover the window at {args.pixel_m} m")
    dates = tags["dates"].split(",")

    on_w = in_window(refs, w.row, w.col, w.size)
    hit = refs[on_w & found] - (w.row, w.col)
    miss = refs[on_w & ~found] - (w.row, w.col)
    det_on_w = in_window(det, w.row, w.col, w.size)
    d = det[det_on_w] - (w.row, w.col)
    photo = s.image[w.row : w.row + w.size, w.col : w.col + w.size]

    plt.rcParams.update({"font.size": 9, "text.color": TEXT})
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.9))
    extent = (-0.5, w.size - 0.5, w.size - 0.5, -0.5)  # pixel centres at integer coordinates
    axes[0].imshow(photo, cmap="gray", vmin=0, vmax=255, extent=extent, interpolation="antialiased")
    axes[1].imshow(rgb, extent=extent, interpolation="antialiased")
    years = sorted({x[:4] for x in dates})
    titles = ("1940s, Lund University's aerial photograph", f"{'-'.join(years)}, Lantmäteriet's orthophoto")
    for ax, title in zip(axes, titles, strict=True):
        ax.scatter(miss[:, 1], miss[:, 0], s=110, facecolors="none", edgecolors=REPORT, linewidths=2)
        ax.scatter(hit[:, 1], hit[:, 0], s=110, facecolors=REPORT, edgecolors="white", linewidths=1)
        outline = [patheffects.withStroke(linewidth=5, foreground="black")]
        ax.plot([40, 240], [w.size - 40] * 2, color="white", linewidth=3, solid_capstyle="butt", path_effects=outline)
        ax.text(
            140,
            w.size - 60,
            "200 m",
            color="white",
            ha="center",
            va="bottom",
            fontsize=8,
            path_effects=[patheffects.withStroke(linewidth=2.5, foreground="black")],
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(title, loc="left", fontsize=10)
    axes[0].scatter(d[:, 1], d[:, 0], s=70, marker="+", color=MODEL, linewidths=2)
    fig.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="", markersize=9, markerfacecolor=REPORT, markeredgecolor="white"),
            Line2D([], [], marker="o", linestyle="", markersize=9, markerfacecolor="none", markeredgecolor=REPORT, mew=2),
            Line2D([], [], marker="+", linestyle="", markersize=9, color=MODEL, mew=2),
        ],
        labels=["Report point, 1940s, found by model 2", "Report point, 1940s, missed", "Model 2 detection"],
        loc="lower left",
        bbox_to_anchor=(0.005, 0.07),
        ncol=3,
        frameon=False,
        fontsize=8,
        handletextpad=0.3,
        columnspacing=1.4,
    )
    fig.text(
        0.012,
        0.015,
        "Left: photograph, Lantmäteriet; scanning, rectifying and distribution: GIS Centre, Lund University.\n"
        f"Right: {ORTHO_CREDIT}. Report points: Länsstyrelsen i Skåne (2005), figure A.1.",
        fontsize=7,
        color=MUTED,
        linespacing=1.5,
    )
    fig.subplots_adjust(left=0.012, right=0.988, top=0.94, bottom=0.135, wspace=0.03)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160, facecolor="white")

    eligible = eligible_windows(windows, args.min_forest, args.max_forest)
    result = {
        "rule": {
            "window_m": args.window_m,
            "step_m": args.step_m,
            "min_forest": args.min_forest,
            "max_forest": args.max_forest,
            "target_recall": float(target),
            "threshold": threshold,
            "pixel_m": args.pixel_m,
        },
        "windows_inside_mask_without_buildings": len(windows),
        "windows_eligible": [asdict(c) for c in eligible],
        "window": asdict(w),
        "bounds_sweref99tm": box,
        "orthophoto": {"file": ortho_path.as_posix(), "items": tags["items"].split(","), "dates": dates},
        "detections": len(d),
        "detections_matched": int(det_matched[det_on_w].sum()),
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
