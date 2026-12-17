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

from skanska_smavatten.geo import sheet_bbox_sweref

BASE_URL = "https://aerialtiles.gis.lu.se"
USER_AGENT = "geo-research-script/0.1"


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return resp.read()


def fetch_grid() -> dict:
    """Returns the tile index as GeoJSON."""
    return json.loads(_get(f"{BASE_URL}/grid_3006.json"))


def tiles_for_sheets(grid: dict, sheets: list[str], margin_m: float = 200) -> list[str]:
    """Returns the names of grid tiles that intersect any of the sheets' bounding boxes."""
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
    """Downloads and unzips tiles into out_dir/zip and out_dir/tif, skipping existing files."""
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
    """Mosaics all tiles in tif_dir over bounds; returns (uint8 array, affine transform). 0 is nodata."""
    sources = [rasterio.open(p) for p in sorted(glob.glob(str(tif_dir / "*.tif")))]
    try:
        arr, transform = merge(sources, bounds=bounds, nodata=0)
    finally:
        for src in sources:
            src.close()
    return arr[0], transform
