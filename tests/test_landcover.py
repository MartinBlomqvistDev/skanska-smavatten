import sqlite3
import struct
from pathlib import Path

import numpy as np
import pytest
import shapely
from affine import Affine

from skanska_smavatten.landcover import (
    building_geometries,
    forest_polygons,
    forest_share,
    gpkg_wkb,
    raster_bounds,
    water_polygons,
)
from skanska_smavatten.sheets import SheetData


def _blob(geometry: shapely.Geometry, envelope: bool = True) -> bytes:
    """A GeoPackage geometry blob, little-endian, with an xy envelope or none."""
    flags = 0b011 if envelope else 0b001
    header = b"GP" + bytes([0, flags]) + struct.pack("<i", 3006)
    bounds = shapely.bounds(geometry)
    env = struct.pack("<4d", bounds[0], bounds[2], bounds[1], bounds[3]) if envelope else b""
    return header + env + shapely.to_wkb(geometry)


def _gpkg(path: Path, features: list[tuple[shapely.Geometry, int]]) -> Path:
    """The tables of a mark layer that mark_polygons reads: features and their spatial index."""
    with sqlite3.connect(path) as con:
        con.execute("CREATE TABLE mark (fid INTEGER PRIMARY KEY, geom BLOB, objekttypnr INTEGER)")
        con.execute("CREATE VIRTUAL TABLE rtree_mark_geom USING rtree(id, minx, maxx, miny, maxy)")
        for fid, (geometry, kind) in enumerate(features, start=1):
            con.execute("INSERT INTO mark VALUES (?, ?, ?)", (fid, _blob(geometry), kind))
            west, south, east, north = shapely.bounds(geometry)
            con.execute("INSERT INTO rtree_mark_geom VALUES (?, ?, ?, ?, ?)", (fid, west, east, south, north))
    return path


def _sheet() -> SheetData:
    """A 100 x 100 m sheet at 1 m per pixel whose mask leaves out its bottom 20 rows."""
    mask = np.ones((100, 100), dtype=bool)
    mask[80:] = False
    tr = Affine(1.0, 0.0, 1000.0, 0.0, -1.0, 2100.0)
    return SheetData("s1", np.ones((100, 100), np.uint8), mask, tr, np.zeros((0, 2)), (0.0, 0.0), False)


def test_gpkg_wkb_skips_the_header_and_envelope() -> None:
    square = shapely.box(0, 0, 10, 10)
    for envelope in (True, False):
        assert shapely.from_wkb(gpkg_wkb(_blob(square, envelope))).equals(square)
    with pytest.raises(ValueError, match="not a GeoPackage"):
        gpkg_wkb(shapely.to_wkb(square))


def test_forest_polygons_keeps_forest_near_the_bounds(tmp_path: Path) -> None:
    conifer, broadleaf = shapely.box(1000, 2000, 1050, 2100), shapely.box(1050, 2050, 1060, 2060)
    field, far_forest = shapely.box(1050, 2000, 1100, 2100), shapely.box(5000, 5000, 5010, 5010)
    gpkg = _gpkg(tmp_path / "mark.gpkg", [(conifer, 2645), (broadleaf, 2646), (field, 2642), (far_forest, 2645)])
    found = forest_polygons(gpkg, raster_bounds(_sheet()))
    assert sorted(p.area for p in found) == [100.0, 5000.0]


def test_water_polygons_keeps_the_four_water_classes(tmp_path: Path) -> None:
    kinds = [2631, 2632, 2633, 2634, 2642, 2645]
    boxes = [shapely.box(1000 + 10 * i, 2000, 1005 + 10 * i, 2000 + i + 1) for i in range(len(kinds))]
    gpkg = _gpkg(tmp_path / "mark.gpkg", list(zip(boxes, kinds, strict=True)))
    found = water_polygons(gpkg, raster_bounds(_sheet()))
    assert sorted(p.area for p in found) == [5.0, 10.0, 15.0, 20.0]


def test_forest_share_counts_only_the_mask() -> None:
    sheet = _sheet()
    assert raster_bounds(sheet) == (1000.0, 2000.0, 1100.0, 2100.0)
    # The west half of the sheet is forest; the mask covers rows 0 to 79.
    assert forest_share(sheet, [shapely.box(1000, 2000, 1050, 2100)]) == pytest.approx(0.5)
    # A forest strip over the unmasked bottom rows adds nothing.
    assert forest_share(sheet, [shapely.box(1050, 2000, 1100, 2020)]) == 0.0
    # The top 40 rows are forest: 40 of the 80 masked rows.
    assert forest_share(sheet, [shapely.box(1000, 2060, 1100, 2100)]) == pytest.approx(0.5)
    assert forest_share(sheet, []) == 0.0


def test_building_geometries_reads_polygons_and_points_near_the_bounds(tmp_path: Path) -> None:
    gpkg = tmp_path / "byggnadsverk.gpkg"
    near_house, far_house = shapely.box(1010, 2010, 1020, 2020), shapely.box(5000, 5000, 5010, 5010)
    near_point, far_point = shapely.Point(1090, 2050), shapely.Point(6000, 6000)
    with sqlite3.connect(gpkg) as con:
        for table, geometries in (("byggnad", [near_house, far_house]), ("byggnadspunkt", [near_point, far_point])):
            con.execute(f"CREATE TABLE {table} (fid INTEGER PRIMARY KEY, geom BLOB)")
            con.execute(f"CREATE VIRTUAL TABLE rtree_{table}_geom USING rtree(id, minx, maxx, miny, maxy)")
            for fid, geometry in enumerate(geometries, start=1):
                con.execute(f"INSERT INTO {table} VALUES (?, ?)", (fid, _blob(geometry)))
                west, south, east, north = shapely.bounds(geometry)
                con.execute(f"INSERT INTO rtree_{table}_geom VALUES (?, ?, ?, ?, ?)", (fid, west, east, south, north))
    found = building_geometries(gpkg, raster_bounds(_sheet()))
    assert sorted(g.geom_type for g in found) == ["Point", "Polygon"]
    assert any(g.equals(near_house) for g in found) and any(g.equals(near_point) for g in found)
