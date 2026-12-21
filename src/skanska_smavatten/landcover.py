"""Forest and water today, and buildings, from Lantmäteriet's Topografi 10."""

import sqlite3
from pathlib import Path

import numpy as np
import shapely
from rasterio.features import rasterize

from skanska_smavatten.sheets import SheetData

# objekttypnr of the forest classes in the mark layer: Barr- och blandskog and Lövskog.
FOREST_TYPES = (2645, 2646)
# objekttypnr of the water classes in the mark layer: Hav, Sjö, Vattendragsyta and Anlagt vatten.
WATER_TYPES = (2631, 2632, 2633, 2634)
# Tables of the byggnadsverk layer that hold buildings, as polygons and as points.
BUILDING_TABLES = ("byggnad", "byggnadspunkt")
# Bytes of the envelope that follows the 8-byte GeoPackage geometry header, by envelope code.
ENVELOPE_BYTES = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}


def gpkg_wkb(blob: bytes) -> bytes:
    """The well-known binary geometry inside a GeoPackage geometry blob.

    The blob starts with the magic bytes 'GP', a version byte, a flags byte and a 4-byte SRS id,
    followed by an envelope whose size is given by bits 1 to 3 of the flags.

    Args:
        blob: A geometry value from a GeoPackage feature table.

    Returns:
        The WKB that follows the header and envelope.

    Raises:
        ValueError: If the blob is not a GeoPackage geometry or has an unknown envelope code.
    """
    if blob[:2] != b"GP":
        raise ValueError("not a GeoPackage geometry blob")
    code = (blob[3] >> 1) & 0b111
    if code not in ENVELOPE_BYTES:
        raise ValueError(f"unknown GeoPackage envelope code {code}")
    return blob[8 + ENVELOPE_BYTES[code] :]


def mark_polygons(gpkg: Path, bounds: tuple[float, float, float, float], types: tuple[int, ...]) -> list[shapely.Geometry]:
    """Polygons of the given classes of Topografi 10's mark layer whose bounding boxes meet the bounds.

    Args:
        gpkg: The mark layer GeoPackage, such as mark_ln12.gpkg, in SWEREF 99 TM.
        bounds: (west, south, east, north) in SWEREF 99 TM metres.
        types: objekttypnr of the classes to read.

    Returns:
        The polygons, found through the layer's spatial index.
    """
    west, south, east, north = bounds
    query = (
        "SELECT m.geom FROM mark AS m JOIN rtree_mark_geom AS r ON m.fid = r.id "
        "WHERE r.maxx >= ? AND r.minx <= ? AND r.maxy >= ? AND r.miny <= ? "
        f"AND m.objekttypnr IN ({', '.join('?' * len(types))})"
    )
    with sqlite3.connect(gpkg) as con:
        rows = con.execute(query, (west, east, south, north, *types)).fetchall()
    return [shapely.from_wkb(gpkg_wkb(blob)) for (blob,) in rows]


def forest_polygons(gpkg: Path, bounds: tuple[float, float, float, float]) -> list[shapely.Geometry]:
    """Forest polygons (Barr- och blandskog and Lövskog) of the mark layer that meet the bounds."""
    return mark_polygons(gpkg, bounds, FOREST_TYPES)


def water_polygons(gpkg: Path, bounds: tuple[float, float, float, float]) -> list[shapely.Geometry]:
    """Water polygons (Hav, Sjö, Vattendragsyta and Anlagt vatten) of the mark layer that meet the bounds."""
    return mark_polygons(gpkg, bounds, WATER_TYPES)


def building_geometries(gpkg: Path, bounds: tuple[float, float, float, float]) -> list[shapely.Geometry]:
    """Buildings of Topografi 10's byggnadsverk layer whose bounding boxes meet the given bounds.

    Both the building polygons (table byggnad) and the buildings drawn as points (table
    byggnadspunkt) are read.

    Args:
        gpkg: The byggnadsverk layer GeoPackage, such as byggnadsverk_ln12.gpkg, in SWEREF 99 TM.
        bounds: (west, south, east, north) in SWEREF 99 TM metres.

    Returns:
        The polygons and points, found through each table's spatial index.
    """
    west, south, east, north = bounds
    found = []
    with sqlite3.connect(gpkg) as con:
        for table in BUILDING_TABLES:
            query = (
                f"SELECT t.geom FROM {table} AS t JOIN rtree_{table}_geom AS r ON t.fid = r.id "
                "WHERE r.maxx >= ? AND r.minx <= ? AND r.maxy >= ? AND r.miny <= ?"
            )
            found += [shapely.from_wkb(gpkg_wkb(blob)) for (blob,) in con.execute(query, (west, east, south, north))]
    return found


def forest_share(data: SheetData, polygons: list[shapely.Geometry]) -> float:
    """Share of the sheet mask whose pixel centres lie in a forest polygon.

    Args:
        data: The prepared sheet; its mask and transform define the pixels.
        polygons: Forest polygons in SWEREF 99 TM.

    Returns:
        Forest pixels inside the mask divided by all pixels of the mask.

    Raises:
        ValueError: If the mask is empty.
    """
    if not data.mask.any():
        raise ValueError(f"the mask of {data.sheet} is empty")
    if not polygons:
        return 0.0
    forest = rasterize(((p, 1) for p in polygons), out_shape=data.mask.shape, transform=data.transform, dtype="uint8")
    return float(forest[data.mask].mean())


def burn(polygons: list[shapely.Geometry], data: SheetData) -> np.ndarray:
    """Polygons burnt onto a sheet's grid, 1 where a pixel centre lies in one."""
    if not polygons:
        return np.zeros(data.mask.shape, dtype=np.uint8)
    return rasterize(((p, 1) for p in polygons), out_shape=data.mask.shape, transform=data.transform, dtype="uint8")


def raster_bounds(data: SheetData) -> tuple[float, float, float, float]:
    """(west, south, east, north) of a north-up sheet raster in SWEREF 99 TM metres."""
    rows, cols = data.mask.shape
    west, north = data.transform @ (0, 0)
    east, south = data.transform @ (cols, rows)
    return min(west, east), min(south, north), max(west, east), max(south, north)
