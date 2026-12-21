"""Lund University's 1940s aerial photo tiles: index, download and mosaicking.

Tiles are 10 x 10 km single-band GeoTIFFs at 1 m in SWEREF 99 TM, published by the GIS Centre
at Lund University from Lantmäteriet's photographs.
"""

import glob
import json
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.merge import merge

from skanska_smavatten.geo import require_metre_grid, sheet_bbox_sweref

BASE_URL = "https://aerialtiles.gis.lu.se"
USER_AGENT = "geo-research-script/0.1"


def _get(url: str) -> bytes:
    """Fetches a URL with the project's user agent and returns the response body."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return resp.read()


def fetch_grid() -> dict:
    """Returns the tile index as GeoJSON.

    Returns:
        The parsed grid_3006.json: a FeatureCollection with one polygon per tile in SWEREF 99 TM
        and the tile's name in each feature's properties.
    """
    return json.loads(_get(f"{BASE_URL}/grid_3006.json"))


def tiles_for_sheets(grid: dict, sheets: list[str], margin_m: float = 200) -> list[str]:
    """Returns the names of grid tiles that intersect any of the sheets' bounding boxes.

    Args:
        grid: Tile index as returned by fetch_grid.
        sheets: Economic map sheet codes.
        margin_m: Distance in metres added to every side of each sheet's SWEREF 99 TM box.

    Returns:
        Sorted, unique tile names. Intersection is tested on each tile's bounding box.
    """
    names: set[str] = set()
    for sheet in sheets:
        w, s, e, n = sheet_bbox_sweref(sheet, margin_m=margin_m)
        for feature in grid["features"]:
            ring = feature["geometry"]["coordinates"][0]
            xs = [p[0] for p in ring]
            ys = [p[1] for p in ring]
            if min(xs) < e and max(xs) > w and min(ys) < n and max(ys) > s:
                names.add(feature["properties"]["name"])
    return sorted(names)


def download_tiles(names: list[str], out_dir: Path) -> list[Path]:
    """Downloads and unzips tiles into out_dir/zip and out_dir/tif, skipping existing files.

    Waits one second after each download.

    Args:
        names: Tile names as returned by tiles_for_sheets.
        out_dir: Directory under which zip/ and tif/ are created.

    Returns:
        Paths to the zip archives, one per name, in the order given.
    """
    zip_dir, tif_dir = out_dir / "zip", out_dir / "tif"
    zip_dir.mkdir(parents=True, exist_ok=True)
    tif_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in names:
        zip_path = zip_dir / f"{name}.zip"
        if not zip_path.exists():
            zip_path.write_bytes(_get(f"{BASE_URL}/tiles/zipped/{name}.zip"))
            time.sleep(1)
        if not (tif_dir / f"{name}.tif").exists():
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(tif_dir)
        paths.append(zip_path)
    return paths


def load_window(tif_dir: Path, bounds: tuple[float, float, float, float]) -> tuple[np.ndarray, Affine]:
    """Mosaics all tiles in tif_dir over bounds; returns (uint8 array, affine transform). 0 is nodata.

    Args:
        tif_dir: Directory holding the tile GeoTIFFs.
        bounds: (west, south, east, north) in SWEREF 99 TM metres.

    Returns:
        A (rows, cols) array of the first band at the tiles' 1 m resolution, and the affine
        transform that maps (col, row) pixel coordinates to SWEREF 99 TM (easting, northing).

    Raises:
        ValueError: If a tile is not north-up at 1 m per pixel.
    """
    sources = [rasterio.open(p) for p in sorted(glob.glob(str(tif_dir / "*.tif")))]
    try:
        for src in sources:
            require_metre_grid(src.transform, Path(src.name).name)
        arr, transform = merge(sources, bounds=bounds, nodata=0)
    finally:
        for src in sources:
            src.close()
    return arr[0], transform
