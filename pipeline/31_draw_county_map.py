"""Draws the map of small waters in the 1940s photographs of all of Skåne.

Every place of out/county_map/small_waters_1940s.csv is a dot. Its colour tells whether today's
map shows water within 50 m. The ground is Skåne's land area in Topografi 10 on a 100 m grid.

Needs the figures dependency group: uv sync --group figures

Usage:
    python pipeline/31_draw_county_map.py --out docs/img/county_map.png
"""

import argparse
import csv
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import shapely  # noqa: E402
from affine import Affine  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from rasterio.features import rasterize  # noqa: E402

from skanska_smavatten.landcover import gpkg_wkb  # noqa: E402

NOT_ON_MAP = "#f47230"
ON_MAP = "#257de0"
LAND = "#ececec"
TEXT = "#191919"
MUTED = "#666666"
SEA = 2631
GRID_M = 100
# SWEREF 99 TM easting and northing of town centres, to the nearest 100 m.
TOWNS = {
    "Ängelholm": (367500, 6235200),
    "Helsingborg": (356400, 6213600),
    "Landskrona": (364200, 6193900),
    "Lund": (386500, 6174700),
    "Malmö": (374000, 6163900),
    "Trelleborg": (383200, 6138200),
    "Ystad": (425300, 6143300),
    "Simrishamn": (459000, 6157000),
    "Kristianstad": (447500, 6209600),
    "Hässleholm": (423400, 6224500),
}


def land_grid(gpkg: Path) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Skåne's land on a grid of GRID_M, and the grid's (west, east, south, north) in metres."""
    with sqlite3.connect(gpkg) as con:
        rows = con.execute("SELECT geom FROM mark WHERE objekttypnr != ?", (SEA,))
        land = shapely.from_wkb([gpkg_wkb(blob) for (blob,) in rows])
    west, south, east, north = shapely.total_bounds(land)
    west, south = GRID_M * np.floor(west / GRID_M), GRID_M * np.floor(south / GRID_M)
    cols, rows_n = int(np.ceil((east - west) / GRID_M)), int(np.ceil((north - south) / GRID_M))
    top = south + rows_n * GRID_M
    grid = rasterize(land, out_shape=(rows_n, cols), transform=Affine(GRID_M, 0, west, 0, -GRID_M, top))
    return grid.astype(bool), (west, west + cols * GRID_M, south, top)


def main() -> None:
    """Draws the map and writes the PNG."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--places", type=Path, default=Path("out/county_map/small_waters_1940s.csv"))
    parser.add_argument("--mark", type=Path, default=Path("data/topografi10/mark/mark_ln12.gpkg"))
    parser.add_argument("--out", type=Path, default=Path("docs/img/county_map.png"))
    args = parser.parse_args()
    with args.places.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    places = np.array([(float(row["easting"]), float(row["northing"])) for row in rows])
    on_map = np.array([row["water_on_todays_map"] == "True" for row in rows])
    land, extent = land_grid(args.mark)

    plt.rcParams["font.family"] = ["Segoe UI", "Arial", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(9, 9.6), dpi=160)
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.05, top=0.87)
    ax.imshow(np.ma.masked_equal(land, 0), cmap=ListedColormap([LAND]), extent=extent, interpolation="nearest")
    order = np.random.default_rng(0).permutation(len(places))
    colours = np.where(on_map, ON_MAP, NOT_ON_MAP)[order]
    ax.scatter(places[order, 0], places[order, 1], s=3.2, c=colours, linewidths=0)
    for name, (east, north) in TOWNS.items():
        halo = [patheffects.withStroke(linewidth=2.6, foreground="white")]
        ax.text(east, north, name, fontsize=9.5, color=TEXT, ha="center", va="center", path_effects=halo)
    west, east, south, north = extent
    ax.plot([east - 24000, east - 4000], [south + 4000] * 2, color=TEXT, linewidth=1.5)
    ax.text(east - 14000, south + 5000, "20 km", fontsize=9.5, color=TEXT, ha="center", va="bottom")
    ax.set(xlim=(west - 1000, east + 1000), ylim=(south - 1000, north + 1000), aspect="equal")
    ax.axis("off")
    count = f"{len(places):,}"
    fig.text(0.03, 0.965, f"{count} places marked as small waters in the 1940s", fontsize=15, color=TEXT, weight="bold")
    share = "The map holds roughly one small water in five, and few in woodland."
    note = f"{share} An empty area does not mean that there were none."
    fig.text(0.03, 0.94, note, fontsize=10, color=MUTED)
    handles = [
        Line2D([], [], marker="o", linestyle="", markersize=6, color=colour, label=label)
        for colour, label in (
            (NOT_ON_MAP, f"No water within 50 m on today's map ({(~on_map).sum():,})"),
            (ON_MAP, f"Water within 50 m on today's map ({on_map.sum():,})"),
        )
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.018, 0.93), ncols=2, frameon=False, fontsize=10)
    photographs = "Photographs 1938 to 1947: Lantmäteriet and the GIS Centre, Lund University."
    credit = f"{photographs} Today's map: Topografi 10, © Lantmäteriet."
    fig.text(0.03, 0.02, credit, fontsize=8, color=MUTED)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, facecolor="white")
    print(args.out, land.sum() * GRID_M**2 / 1e6, "km2 of land drawn")


if __name__ == "__main__":
    main()
