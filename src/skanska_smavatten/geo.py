"""Coordinate helpers for the economic map sheet grid (RT90) and SWEREF 99 TM."""

import math
from functools import cache

from affine import Affine
from pyproj import Transformer

RT90 = "EPSG:3021"
SWEREF99TM = "EPSG:3006"
WGS84 = "EPSG:4326"

SHEET_SIZE_M = 5_000
INDEX_SIZE_M = 50_000
ORIGIN_NORTHING = 6_100_000
ORIGIN_EASTING = 1_200_000


def require_metre_grid(grid: Affine, name: str) -> None:
    """Stops unless a raster is north-up at 1 m per pixel.

    The package applies distances and areas in metres as pixel counts, which holds only on such a grid.

    Args:
        grid: Affine transform from (col, row) pixel coordinates to metres.
        name: What the raster is, for the error message.

    Raises:
        ValueError: If the pixels are not 1 m, or the grid is rotated or not north-up.
    """
    metre = math.isclose(grid.a, 1.0, abs_tol=1e-6) and math.isclose(grid.e, -1.0, abs_tol=1e-6)
    if not metre or grid.b != 0 or grid.d != 0:
        raise ValueError(f"{name} is not on a north-up 1 m grid; distances in metres would not be pixels")


@cache
def _transformer(src: str, dst: str) -> Transformer:
    """Cached pyproj transformer between two systems, with axes in (x, y) order."""
    return Transformer.from_crs(src, dst, always_xy=True)


def transform(easting: float, northing: float, src: str, dst: str) -> tuple[float, float]:
    """Transforms one point and returns (x, y) in the target system (lon, lat for WGS84).

    Args:
        easting: x coordinate in the source system (metres for RT90 and SWEREF 99 TM).
        northing: y coordinate in the source system (metres for RT90 and SWEREF 99 TM).
        src: Source coordinate reference system, e.g. RT90 or SWEREF99TM.
        dst: Target coordinate reference system, e.g. SWEREF99TM or WGS84.

    Returns:
        The point as (x, y) in the target system: (easting, northing) in metres for RT90 and
        SWEREF 99 TM, (longitude, latitude) in degrees for WGS84.
    """
    return _transformer(src, dst).transform(easting, northing)


def sheet_bounds_rt90(code: str) -> tuple[int, int, int, int]:
    """Returns (west, south, east, north) in RT90 for an economic map sheet such as '3D4g'.

    The index square is a row number (northing, 50 km steps from 6 100 000) and a letter
    (easting, 50 km steps from 1 200 000). The sheet is a digit (northing, 5 km steps from
    the south edge) and a letter (easting, 5 km steps from the west edge).

    Args:
        code: Sheet code of four characters, case-insensitive.

    Returns:
        The sheet's edges as (west, south, east, north) RT90 coordinates in metres. The sheet
        is 5 000 m on each side.

    Raises:
        ValueError: If the code is malformed.
    """
    if len(code) != 4 or not code[0].isdigit() or not code[2].isdigit():
        raise ValueError(f"Malformed sheet code: {code!r}")
    row, col, sub_row, sub_col = int(code[0]), code[1].lower(), int(code[2]), code[3].lower()
    if not ("a" <= col <= "j" and "a" <= sub_col <= "j") or row < 1:
        raise ValueError(f"Malformed sheet code: {code!r}")
    south = ORIGIN_NORTHING + (row - 1) * INDEX_SIZE_M + sub_row * SHEET_SIZE_M
    west = ORIGIN_EASTING + (ord(col) - ord("a")) * INDEX_SIZE_M + (ord(sub_col) - ord("a")) * SHEET_SIZE_M
    return west, south, west + SHEET_SIZE_M, south + SHEET_SIZE_M


def sheet_bbox_sweref(code: str, margin_m: float = 0.0) -> tuple[float, float, float, float]:
    """Returns the SWEREF 99 TM bounding box (west, south, east, north) of a sheet's four corners.

    The sheet is square in RT90 but not in SWEREF 99 TM, so the box encloses the four
    transformed corners and is slightly larger than the sheet.

    Args:
        code: Economic map sheet code such as '3D4g'.
        margin_m: Distance in metres added to every side of the box.

    Returns:
        (west, south, east, north) in SWEREF 99 TM metres.

    Raises:
        ValueError: If the code is malformed.
    """
    w, s, e, n = sheet_bounds_rt90(code)
    corners = [transform(x, y, RT90, SWEREF99TM) for x in (w, e) for y in (s, n)]
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    return min(xs) - margin_m, min(ys) - margin_m, max(xs) + margin_m, max(ys) + margin_m


def inside_sheet(code: str, easting: float, northing: float) -> bool:
    """Tells whether a SWEREF 99 TM point lies inside the RT90 sheet.

    Args:
        code: Economic map sheet code such as '3D4g'.
        easting: SWEREF 99 TM easting in metres.
        northing: SWEREF 99 TM northing in metres.

    Returns:
        True if the point, transformed to RT90, lies on or after the sheet's west and south
        edges and before its east and north edges.

    Raises:
        ValueError: If the code is malformed.
    """
    w, s, e, n = sheet_bounds_rt90(code)
    x, y = transform(easting, northing, SWEREF99TM, RT90)
    return w <= x < e and s <= y < n
