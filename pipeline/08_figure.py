"""Draws the README figure: model detections on one test sheet, and recall per test sheet.

The left panel shows the whole test sheet, so nothing is selected by how the model did. Report
points are drawn found or missed, with the model's detections on top. The right panel shows the
share of report points found on each test sheet by the model and by the baseline.

Needs the figures dependency group: uv sync --group figures

Usage:
    python pipeline/08_figure.py --sheet 2D9h --out docs/img/test_results.png
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

from skanska_smavatten.sheets import load_sheet  # noqa: E402

MODEL = "#f47230"
REPORT = "#257de0"
BASELINE = "#8c8c8c"
TEXT = "#191919"
MUTED = "#666666"


def found_mask(detections: np.ndarray, references: np.ndarray, radius: float) -> np.ndarray:
    """Which references are matched one to one to a detection within radius, as in pipeline/07_test.py.

    Args:
        detections: (n, 2) array of positions.
        references: (m, 2) array of positions in the same units.
        radius: Match radius in those units.

    Returns:
        Boolean array of length m.
    """
    found = np.zeros(len(references), dtype=bool)
    if len(detections) == 0 or len(references) == 0:
        return found
    d = np.hypot(*(detections[:, None, :] - references[None, :, :]).transpose(2, 0, 1))
    cost = np.where(d <= radius, d, 1e6)
    rows, cols = linear_sum_assignment(cost)
    found[cols[cost[rows, cols] <= radius]] = True
    return found


def main() -> None:
    """Draws the two panels and writes the PNG."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sheet", default="2D9h")
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--test-dir", type=Path, default=Path("out/model/test"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("out/baseline"))
    parser.add_argument("--match-radius-m", type=float, default=25.0)
    parser.add_argument("--out", type=Path, default=Path("docs/img/test_results.png"))
    args = parser.parse_args()

    s = load_sheet(args.prepared / f"{args.sheet}.npz")
    idx = np.clip(s.points.round().astype(int), 0, np.array(s.mask.shape) - 1)
    refs = s.points[s.mask[idx[:, 0], idx[:, 1]]]
    with (args.test_dir / f"{args.sheet}_detections.csv").open(encoding="utf-8") as fh:
        world = np.array([(float(r["easting"]), float(r["northing"])) for r in csv.DictReader(fh)]).reshape(-1, 2)
    cols, rows = ~s.transform * (world[:, 0], world[:, 1])
    det = np.stack([np.asarray(rows) - 0.5, np.asarray(cols) - 0.5], axis=1)
    found = found_mask(det, refs, args.match_radius_m)  # 1 m pixels

    rr, cc = np.nonzero(s.mask)
    r0, r1, c0, c1 = rr.min(), rr.max() + 1, cc.min(), cc.max() + 1
    crop = np.where(s.mask, s.image, 255)[r0:r1, c0:c1]

    summary = json.loads((args.test_dir / "summary.json").read_text(encoding="utf-8"))
    sheets = [row["sheet"] for row in summary["sheets"]]
    model_recall = [100 * row["recall"] for row in summary["sheets"]]
    baseline_recall = []
    for sheet in sheets:
        ev = json.loads((args.baseline_dir / sheet / "evaluation.json").read_text(encoding="utf-8"))
        baseline_recall.append(100 * ev["reference_points_found"] / ev["reference_count"])

    plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT})
    fig, (ax_img, ax_bar) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"width_ratios": [1, 1.05]})

    ax_img.imshow(crop, cmap="gray", vmin=0, vmax=255, interpolation="antialiased")
    hit, miss = refs[found] - (r0, c0), refs[~found] - (r0, c0)
    d = det - (r0, c0)
    ax_img.scatter(miss[:, 1], miss[:, 0], s=34, facecolors="none", edgecolors=REPORT, linewidths=1.6)
    ax_img.scatter(hit[:, 1], hit[:, 0], s=60, facecolors=REPORT, edgecolors="white", linewidths=0.8)
    ax_img.scatter(d[:, 1], d[:, 0], s=30, marker="+", color=MODEL, linewidths=1.6)
    h = r1 - r0
    ax_img.plot([150, 1150], [h - 150] * 2, color="white", linewidth=3, solid_capstyle="butt")
    ax_img.text(650, h - 260, "1 km", color="white", ha="center", va="bottom", fontsize=8)
    ax_img.set_xticks([])
    ax_img.set_yticks([])
    for spine in ax_img.spines.values():
        spine.set_visible(False)
    ax_img.set_title(f"Test sheet {args.sheet}, 1940s photograph", loc="left", fontsize=10)
    ax_img.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor=REPORT, markeredgecolor="white"),
            Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor="none", markeredgecolor=REPORT, mew=2),
            Line2D([], [], marker="+", linestyle="", markersize=9, color=MODEL, mew=2),
        ],
        labels=["Report point, found", "Report point, missed", "Model detection"],
        loc="upper left",
        bbox_to_anchor=(0, -0.01),
        ncol=3,
        frameon=False,
        fontsize=8,
        handletextpad=0.3,
        columnspacing=1.2,
    )

    y = np.arange(len(sheets))
    height = 0.36
    ax_bar.barh(y - height / 2 - 0.01, model_recall, height, color=MODEL, label="Model")
    ax_bar.barh(y + height / 2 + 0.01, baseline_recall, height, color=BASELINE, label="Baseline")
    for yi, m, b in zip(y, model_recall, baseline_recall, strict=True):
        ax_bar.text(m + 0.6, yi - height / 2 - 0.01, f"{m:.0f} %", va="center", fontsize=8, color=TEXT)
        ax_bar.text(b + 0.6, yi + height / 2 + 0.01, f"{b:.0f} %", va="center", fontsize=8, color=TEXT)
    ax_bar.set_yticks(y, sheets)
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0, 100)
    ax_bar.set_xlabel("Report points found (%)", color=MUTED)
    ax_bar.tick_params(colors=MUTED, length=0)
    ax_bar.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    ax_bar.set_axisbelow(True)
    for name, spine in ax_bar.spines.items():
        spine.set_visible(name == "left")
        spine.set_color("#bfbfbf")
    ax_bar.set_title("The model's three test sheets", loc="left", fontsize=10)
    ax_bar.legend(loc="lower right", frameon=False, fontsize=8)

    fig.text(
        0.01,
        0.01,
        "Photograph: Lantmäteriet; scanning, rectifying and distribution: GIS Centre, Lund University. "
        "Report points: Länsstyrelsen i Skåne (2005), figure A.1.",
        fontsize=7,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160, facecolor="white")
    n_hit, n_miss, n_det = len(hit), len(miss), len(d)
    print(f"{args.sheet}: {n_hit} found, {n_miss} missed, {n_det} detections")
    print(f"model {np.round(model_recall, 1)}, baseline {np.round(baseline_recall, 1)}")


if __name__ == "__main__":
    main()
