"""Today's orthophoto from Lantmäteriet (Ortofoto Nedladdning), read over a small window.

The orthophotos are published as 2.5 x 2.5 km cloud-optimised GeoTIFFs at 0.16 m, one collection
per production block and year (such as orto-a2-2026), in Lantmäteriet's STAC API for images.
Only the tiles' blocks under the window are read, with HTTP range requests. Item search is
open; reading the files needs a Geotorget login with access to Ortofoto Nedladdning, sent as
HTTP Basic auth (relief.gdal_options).

The pixels stay on local machines (data/orthophoto/). The README describes the one crop that is
published in a figure.
"""

from collections.abc import Iterable
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rasterio
import shapely
from affine import Affine
from rasterio.enums import Resampling
from rasterio.io import DatasetReader
from rasterio.warp import reproject

from skanska_smavatten.geo import SWEREF99TM
from skanska_smavatten.relief import item_bbox, items_covering

STAC_URL = "https://api.lantmateriet.se/stac-bild/v1"
RGB_BANDS = (1, 2, 3)


def collection_year(collection: str) -> int | None:
    """The year of a yearly orthophoto collection, such as 2026 for orto-a2-2026.

    Args:
        collection: A collection id of the image STAC API.

    Returns:
        The year, or None for any other collection, such as orto-dsm-cog or the historical
        orthophotos (orto-historiska-1940-1959).
    """
    parts = collection.split("-")
    if len(parts) == 3 and parts[0] == "orto" and len(parts[2]) == 4 and parts[2].isdigit():
        return int(parts[2])
    return None


def colour_items(features: list[dict], bounds: tuple[float, float, float, float]) -> list[dict]:
    """The items of the most recent colour orthophoto whose tiles together cover a box.

    Items count when their collection is a yearly orthophoto collection and their spectral type
    starts with rgb. Collections are tried from the latest year, and within a year by collection
    id; the first whose items' extents cover the box wins.

    Args:
        features: STAC items as parsed JSON, from relief.search_features.
        bounds: (west, south, east, north) in SWEREF 99 TM metres.

    Returns:
        The winning collection's items that overlap the box, sorted by id.

    Raises:
        ValueError: If no collection covers the box, or an item is not in SWEREF 99 TM.
    """
    by_collection: dict[str, list[dict]] = {}
    for item in features:
        collection = item.get("collection", "")
        colour = str(item.get("properties", {}).get("spektraltyp", "")).lower().startswith("rgb")
        if collection_year(collection) is not None and colour:
            by_collection.setdefault(collection, []).append(item)
    box = shapely.box(*bounds)
    for collection in sorted(by_collection, key=lambda c: (-(collection_year(c) or 0), c)):
        items = items_covering(by_collection[collection], bounds)
        extents = [item_bbox(item) for item in items]
        if items and all(extents) and shapely.union_all([shapely.box(*e) for e in extents]).covers(box):
            return items
    raise ValueError(f"No colour orthophoto collection covers {bounds}")


def colour_onto_grid(
    sources: Iterable[DatasetReader], bounds: tuple[float, float, float, float], pixel_m: float
) -> tuple[np.ndarray, Affine]:
    """Resamples the red, green and blue bands of one or more tiles onto a grid over a box.

    The grid starts at the box's north-west corner. Each source is warped onto the whole grid by
    area-weighted averaging, so a target pixel at a tile edge is not shifted. A target pixel
    takes its value from the first source whose extent holds its centre and that has data there;
    a pixel that comes out zero in all three bands, as nodata does, counts as empty.

    Args:
        sources: Open tiles in SWEREF 99 TM.
        bounds: (west, south, east, north) in SWEREF 99 TM metres; the sides must be whole
            multiples of pixel_m.
        pixel_m: Pixel size of the result, in metres.

    Returns:
        uint8 array of shape (rows, cols, 3) and its pixel to SWEREF 99 TM transform.

    Raises:
        ValueError: If a side is not a whole multiple of pixel_m, or the sources leave a target
            pixel empty.
    """
    west, south, east, north = bounds
    cols, rows = round((east - west) / pixel_m), round((north - south) / pixel_m)
    if abs(cols * pixel_m - (east - west)) > 1e-6 or abs(rows * pixel_m - (north - south)) > 1e-6:
        raise ValueError(f"The sides of {bounds} are not whole multiples of {pixel_m} m")
    transform = Affine(pixel_m, 0.0, west, 0.0, -pixel_m, north)
    xs = west + (np.arange(cols) + 0.5) * pixel_m
    ys = north - (np.arange(rows) + 0.5) * pixel_m
    rgb = np.zeros((len(RGB_BANDS), rows, cols), np.uint8)
    filled = np.zeros((rows, cols), bool)
    for src in sources:
        left, bottom, right, top = src.bounds
        take = ((ys >= bottom) & (ys < top))[:, None] & ((xs >= left) & (xs < right))[None, :] & ~filled
        if not take.any():
            continue
        part = np.zeros_like(rgb)
        reproject(
            rasterio.band(src, list(RGB_BANDS)),
            part,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=transform,
            dst_crs=SWEREF99TM,
            dst_nodata=0,
            resampling=Resampling.average,
        )
        take &= part.any(axis=0)
        rgb[:, take] = part[:, take]
        filled |= take
    if not filled.all():
        raise ValueError(f"The tiles leave part of {bounds} empty")
    return np.moveaxis(rgb, 0, -1), transform


def read_colour(hrefs: list[str], bounds: tuple[float, float, float, float], pixel_m: float) -> tuple[np.ndarray, Affine]:
    """Reads the red, green and blue bands over a box from cloud-optimised GeoTIFFs over HTTP.

    Call it inside rasterio.Env(**relief.gdal_options(user, password)).

    Args:
        hrefs: URLs of the tiles, from the data assets of colour_items.
        bounds: (west, south, east, north) in SWEREF 99 TM metres.
        pixel_m: Pixel size of the result, in metres.

    Returns:
        uint8 array of shape (rows, cols, 3) and its pixel to SWEREF 99 TM transform, as
        colour_onto_grid gives them.
    """
    with ExitStack() as stack:
        sources = [stack.enter_context(rasterio.open(f"/vsicurl/{href}")) for href in hrefs]
        return colour_onto_grid(sources, bounds, pixel_m)


def save_colour(path: Path, rgb: np.ndarray, transform: Affine, tags: dict[str, str]) -> None:
    """Writes an RGB window as a GeoTIFF, with text tags such as the ids of the items it was read from.

    The file is written under a temporary name next to path and then renamed, so a failed
    write never leaves a partial file at path or beside it.

    Args:
        path: Target .tif path.
        rgb: uint8 array of shape (rows, cols, 3).
        transform: Pixel to SWEREF 99 TM transform.
        tags: Text tags to store in the file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.stem + ".partial.tif")
    profile = {
        "driver": "GTiff",
        "width": rgb.shape[1],
        "height": rgb.shape[0],
        "count": 3,
        "dtype": "uint8",
        "crs": SWEREF99TM,
        "transform": transform,
        "compress": "deflate",
    }
    try:
        with rasterio.open(partial, "w", **profile) as dst:
            dst.write(np.moveaxis(rgb, -1, 0))
            dst.update_tags(**tags)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def load_colour(path: Path) -> tuple[np.ndarray, Affine, dict[str, str]]:
    """Reads an RGB window written by save_colour.

    Args:
        path: The .tif path.

    Returns:
        uint8 array of shape (rows, cols, 3), its transform, and its text tags.
    """
    with rasterio.open(path) as src:
        rgb = np.moveaxis(src.read(list(RGB_BANDS)), 0, -1)
        return rgb, src.transform, dict(src.tags())
