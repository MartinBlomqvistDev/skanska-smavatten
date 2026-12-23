"""Later orthophotos of the report's sheets (docs/later_photos_protocol.md): item choice, reading and resampling.

Lantmäteriet's historical orthophotos (Ortofoto Nedladdning) are 5 x 5 km cloud-optimised GeoTIFFs
in RT90, one file per economic map sheet and flight year. A sheet's own file and the strips of
its neighbours under the margin are read with HTTP range requests and kept as one window in
the files' own pixel grid. The window is then resampled onto the grid of the sheet's 1940s
photograph. Item search is open; reading the files needs a Geotorget login with access to
Ortofoto Nedladdning, sent as HTTP Basic auth (relief.gdal_options).

The pixels stay on local machines (data/later_photos/).
"""

from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.io import DatasetReader
from rasterio.warp import reproject
from rasterio.windows import Window
from scipy.ndimage import label
from scipy.spatial import cKDTree

from skanska_smavatten.geo import RT90, SHEET_SIZE_M, SWEREF99TM, sheet_bbox_sweref, sheet_bounds_rt90
from skanska_smavatten.orthophoto import STAC_URL
from skanska_smavatten.relief import (
    MIN_WEIGHT,
    gdal_options,
    grid_bounds,
    item_bbox,
    item_crs,
    read_credentials,
    search_features,
    source_mask,
)
from skanska_smavatten.sheets import MARGIN_M, SheetData, sheet_mask, world_to_pixels

COLLECTIONS = "orto-historiska-1980-1989,orto-historiska-1990-1999,orto-historiska-2000-2004"
SPECTRAL_TYPE = "pan"
RESAMPLING = {"bilinear": Resampling.bilinear, "average": Resampling.average}
PAD_M = 4  # read beyond the target grid, so that its outermost pixels have all their neighbours


@dataclass(frozen=True)
class SourceWindow:
    """The orthophotos over one sheet and its margin, in the files' own RT90 pixel grid.

    Attributes:
        photo: uint8 grey levels, 0 where no file has data. Shape (rows, cols).
        covered: True where a file has data. Boolean, same shape as photo.
        transform: Pixel to RT90 affine transform.
        items: Ids of the files with pixels in the window, the sheet's own file first.
    """

    photo: np.ndarray
    covered: np.ndarray
    transform: Affine
    items: tuple[str, ...]


def flight_year(item: dict) -> int:
    """The flight year of a historical orthophoto item."""
    return int(item["properties"]["flygar"])


def photo_items(
    features: list[dict], sheet: str, first_year: int, last_year: int, own_year: int | None = None
) -> list[dict]:
    """The orthophotos to read for one sheet: its own file, then one per neighbouring sheet.

    Only black-and-white files (spektraltyp pan) flown in the given years count. The sheet must
    have exactly one. A neighbour takes the file from the year nearest the sheet's own and, on a
    tie, the earlier one. A neighbour without a file is left out.

    Args:
        features: STAC items as parsed JSON, from relief.search_features.
        sheet: Economic map sheet code.
        first_year: First flight year to use.
        last_year: Last flight year to use.
        own_year: Flight year of the sheet's own file, or None for the only one in the given years.

    Returns:
        The items, the sheet's own first and the neighbours sorted by id.

    Raises:
        ValueError: If the sheet does not have exactly one file, two files of a neighbour share the
            chosen year, or a file is not in RT90.
    """
    by_corner: dict[tuple[int, int], dict[str, dict]] = {}
    for item in features:
        p = item["properties"]
        if p.get("spektraltyp") != SPECTRAL_TYPE or not first_year <= flight_year(item) <= last_year:
            continue
        if item_crs(item) != RT90:
            raise ValueError(f"Item {item['id']} is in {item_crs(item)}, not RT90")
        west, south, *_ = (round(v) for v in item_bbox(item))
        by_corner.setdefault((west, south), {})[item["id"]] = item
    west, south, _, _ = sheet_bounds_rt90(sheet)
    own = [i for i in by_corner.get((west, south), {}).values() if own_year in (None, flight_year(i))]
    if len(own) != 1:
        years = f"{first_year} to {last_year}" if own_year is None else str(own_year)
        raise ValueError(f"{sheet} has {len(own)} orthophotos from {years}, not one")
    year = flight_year(own[0])
    neighbours = []
    for dx in (-SHEET_SIZE_M, 0, SHEET_SIZE_M):
        for dy in (-SHEET_SIZE_M, 0, SHEET_SIZE_M):
            found = list(by_corner.get((west + dx, south + dy), {}).values())
            if (dx, dy) == (0, 0) or not found:
                continue
            found.sort(key=lambda i: (abs(flight_year(i) - year), flight_year(i)))
            if len(found) > 1 and flight_year(found[0]) == flight_year(found[1]):
                raise ValueError(f"{found[0]['id']} and {found[1]['id']} are of the same sheet and year")
            neighbours.append(found[0])
    return own + sorted(neighbours, key=lambda i: i["id"])


def rt90_window(shape: tuple[int, int], transform: Affine) -> tuple[float, float, float, float]:
    """The RT90 box, on whole metres, that holds a SWEREF 99 TM grid and PAD_M around it."""
    to_rt90 = Transformer.from_crs(SWEREF99TM, RT90, always_xy=True)
    west, south, east, north = to_rt90.transform_bounds(*grid_bounds(shape, transform), densify_pts=21)
    return np.floor(west) - PAD_M, np.floor(south) - PAD_M, np.ceil(east) + PAD_M, np.ceil(north) + PAD_M


def check_own_file(src: DatasetReader, sheet: str, pixel_m: float) -> None:
    """Stops unless a file has the sheet's extent, the expected pixel size and one 8-bit band.

    Raises:
        ValueError: If any of them differs.
    """
    if tuple(src.bounds) != tuple(float(v) for v in sheet_bounds_rt90(sheet)):
        raise ValueError(f"{src.name} covers {tuple(src.bounds)}, not sheet {sheet}")
    if src.res != (pixel_m, pixel_m):
        raise ValueError(f"{src.name} has pixels of {src.res} m, not {pixel_m} m")
    if src.count != 1 or src.dtypes[0] != "uint8":
        raise ValueError(f"{src.name} has {src.count} bands of {src.dtypes[0]}, not one of uint8")


def read_window(
    hrefs: dict[str, str],
    sheet: str,
    bounds: tuple[float, float, float, float],
    pixel_m: float,
    opener: Callable[[str], AbstractContextManager[DatasetReader]] = lambda href: rasterio.open(f"/vsicurl/{href}"),
) -> SourceWindow:
    """Reads the files over an RT90 box and joins them in their own pixel grid.

    Over HTTP, call it inside rasterio.Env(**relief.gdal_options(user, password)). The files are
    opened one at a time. Coverage follows each file's extent and its own mark for missing
    data, never the grey level alone.

    Args:
        hrefs: File address per item id, the sheet's own file first.
        sheet: Economic map sheet code.
        bounds: (west, south, east, north) in RT90 metres, on whole pixels.
        pixel_m: Pixel size that every file must have.
        opener: Opens one address as a raster.

    Returns:
        The joined window. Where two files overlap, the first has precedence.

    Raises:
        ValueError: If the sheet's own file fails check_own_file, or a neighbour has another pixel
            size, band layout or pixel grid.
    """
    west, south, east, north = bounds
    rows, cols = round((north - south) / pixel_m), round((east - west) / pixel_m)
    photo, covered = np.zeros((rows, cols), np.uint8), np.zeros((rows, cols), bool)
    used = []
    for k, (item_id, href) in enumerate(hrefs.items()):
        with opener(href) as src:
            if k == 0:
                check_own_file(src, sheet, pixel_m)
            elif src.res != (pixel_m, pixel_m) or src.count != 1 or src.dtypes[0] != "uint8":
                raise ValueError(f"{item_id} has {src.count} bands of {src.dtypes[0]} with pixels of {src.res} m")
            col0, row0 = (src.bounds.left - west) / pixel_m, (north - src.bounds.top) / pixel_m
            if col0 != round(col0) or row0 != round(row0):
                raise ValueError(f"{item_id} is not on the window's pixel grid")
            col0, row0 = round(col0), round(row0)
            r0, r1 = max(row0, 0), min(row0 + src.height, rows)
            c0, c1 = max(col0, 0), min(col0 + src.width, cols)
            if r0 >= r1 or c0 >= c1:
                continue
            window = Window(c0 - col0, r0 - row0, c1 - c0, r1 - r0)
            data = src.read(1, window=window)
            take = source_mask(src, window, data) & ~covered[r0:r1, c0:c1]
            photo[r0:r1, c0:c1][take] = data[take]
            covered[r0:r1, c0:c1] |= take
            used.append(item_id)
    return SourceWindow(photo, covered, Affine(pixel_m, 0, west, 0, -pixel_m, north), tuple(used))


def save_window(path: Path, window: SourceWindow, tags: dict[str, str]) -> None:
    """Writes a source window as a GeoTIFF: band 1 the photograph, band 2 its coverage (255 or 0).

    The file is written under a temporary name and then renamed, so that an interrupted write
    leaves no partial file at path.

    Args:
        path: Target .tif path.
        window: The window to write.
        tags: Further text tags, such as the flight years.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.stem + ".partial.tif")
    rows, cols = window.photo.shape
    profile = {"driver": "GTiff", "height": rows, "width": cols, "count": 2, "dtype": "uint8", "crs": RT90}
    try:
        with rasterio.open(
            partial, "w", transform=window.transform, compress="deflate", tiled=True, interleave="band", **profile
        ) as dst:
            dst.write(window.photo, 1)
            dst.write(window.covered.astype(np.uint8) * 255, 2)
            dst.update_tags(items=",".join(window.items), **tags)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def load_window_file(path: Path) -> tuple[SourceWindow, dict[str, str]]:
    """Reads a source window written by save_window, and its text tags."""
    with rasterio.open(path) as src:
        tags = dict(src.tags())
        window = SourceWindow(src.read(1), src.read(2) > 0, src.transform, tuple(tags["items"].split(",")))
    return window, tags


def sheet_window(
    path: Path, sheet: str, shape: tuple[int, int], transform: Affine, photo: dict, env_file: Path
) -> tuple[SourceWindow, dict[str, str]]:
    """The orthophotos over one sheet's grid, from disk or read from Lantmäteriet and written there first.

    Args:
        path: Where the window is kept.
        sheet: Economic map sheet code.
        shape: (rows, cols) of the grid the window has to cover.
        transform: Pixel to SWEREF 99 TM affine transform of that grid.
        photo: first_year, last_year and pixel_m of the files to use, and own_year where the sheet has several.
        env_file: File with the login.

    Returns:
        The window and its text tags.
    """
    if not path.exists():
        features = search_features(grid_bounds(shape, transform), STAC_URL, COLLECTIONS)
        items = photo_items(features, sheet, photo["first_year"], photo["last_year"], photo.get("own_year"))
        hrefs = {item["id"]: item["assets"]["data"]["href"] for item in items}
        with rasterio.Env(**gdal_options(*read_credentials(env_file))):
            window = read_window(hrefs, sheet, rt90_window(shape, transform), photo["pixel_m"])
        years = {item["id"]: str(flight_year(item)) for item in items}
        save_window(path, window, {"years": ",".join(years[i] for i in window.items)})
    return load_window_file(path)


def metre_grid(sheet: str) -> tuple[tuple[int, int], Affine]:
    """A 1 m SWEREF 99 TM grid on whole metres over a sheet and MARGIN_M around it.

    For a sheet without a 1940s photograph, whose grid the later photographs otherwise take.

    Returns:
        (rows, cols) and the pixel to world affine transform.
    """
    west, south, east, north = sheet_bbox_sweref(sheet, MARGIN_M)
    west, south, east, north = np.floor(west), np.floor(south), np.ceil(east), np.ceil(north)
    return (int(north - south), int(east - west)), Affine(1, 0, west, 0, -1, north)


def without_blank_areas(window: SourceWindow, min_area_m2: float) -> SourceWindow:
    """Marks large areas of grey level 0 as missing photograph.

    Where a flight ends, some files are filled with 0 without a mark for missing data. A connected
    area of covered pixels at 0 counts as missing from the given size; smaller ones are kept as
    photograph.

    Args:
        window: The orthophotos as read.
        min_area_m2: Smallest area, in square metres, that is treated as missing.

    Returns:
        The window with those areas no longer covered.
    """
    labels, _ = label(window.covered & (window.photo == 0))
    pixels = np.bincount(labels.ravel())
    blank = pixels * window.transform.a**2 >= min_area_m2
    blank[0] = False  # label 0 is everything else
    return replace(window, covered=window.covered & ~blank[labels])


def onto_grid(
    window: SourceWindow, shape: tuple[int, int], transform: Affine, resampling: str
) -> tuple[np.ndarray, np.ndarray]:
    """Resamples a source window onto a SWEREF 99 TM grid.

    The photograph and its coverage are resampled alike. A target pixel is covered when at least
    MIN_WEIGHT of its weight falls on covered source pixels. The rest of the package reads
    grey level 0 as missing photograph, so a covered pixel is at least 1.

    Args:
        window: The orthophotos over the grid.
        shape: (rows, cols) of the target grid.
        transform: Pixel to SWEREF 99 TM affine transform of the target grid.
        resampling: 'bilinear' or 'average'.

    Returns:
        uint8 grey levels, 0 where not covered, and the boolean coverage.
    """
    weight, total = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    covered = window.covered.astype(np.float32)
    for source, target in ((covered, weight), (window.photo * covered, total)):
        reproject(
            source,
            target,
            src_transform=window.transform,
            src_crs=RT90,
            dst_transform=transform,
            dst_crs=SWEREF99TM,
            resampling=RESAMPLING[resampling],
            tolerance=0.01,  # the target grid is followed to a hundredth of a source pixel
        )
    valid = weight >= MIN_WEIGHT
    grey = np.zeros(shape, np.uint8)
    grey[valid] = np.clip(np.rint(total[valid] / weight[valid]), 1, 255)
    return grey, valid


def later_sheet(photo_1940: SheetData, grey: np.ndarray, printed: np.ndarray, offset_m: tuple[float, float]) -> SheetData:
    """A prepared sheet of the later photograph on the 1940s photograph's grid.

    Args:
        photo_1940: The sheet as prepared from the 1940s photograph.
        grey: The later photograph on that grid, 0 where not covered, from onto_grid.
        printed: The report's points of the later period as printed, easting and northing.
        offset_m: Shift (east, north) from the printed points to the map.

    Returns:
        The sheet with the later photograph, its mask and the shifted points.

    Raises:
        ValueError: If the photograph does not have the grid's shape.
    """
    if grey.shape != photo_1940.image.shape:
        raise ValueError(f"the photograph of {photo_1940.sheet} has shape {grey.shape}, its grid {photo_1940.image.shape}")
    tr = photo_1940.transform
    mask = sheet_mask(photo_1940.sheet, grey.shape, tr) & (grey > 0)
    offset = (float(offset_m[0]), float(offset_m[1]))
    return SheetData(photo_1940.sheet, grey, mask, tr, world_to_pixels(printed + np.array(offset), tr), offset, False)


def photo_faults(photo_1940: SheetData, later: SheetData, min_share: float, min_grey_sd: float) -> dict:
    """The machine checks of a later photograph: its coverage and its grey level spread.

    Args:
        photo_1940: The sheet as prepared from the 1940s photograph.
        later: The sheet with the later photograph.
        min_share: Smallest share of the 1940s mask that the later mask must cover.
        min_grey_sd: Smallest standard deviation of the grey levels inside the later mask.

    Returns:
        share_of_1940s_cover, share_of_sheet (covered share of the whole sheet), grey_mean, grey_sd,
        and faults, a list naming the checks that failed.
    """
    whole = sheet_mask(later.sheet, later.mask.shape, later.transform)
    share = float((photo_1940.mask & later.mask).sum() / photo_1940.mask.sum())
    grey = later.image[later.mask]
    mean, sd = (float(grey.mean()), float(grey.std())) if len(grey) else (0.0, 0.0)
    faults = [name for name, bad in (("coverage", share < min_share), ("grey levels", sd < min_grey_sd)) if bad]
    return {
        "share_of_1940s_cover": share,
        "share_of_sheet": float(later.mask.sum() / whole.sum()),
        "grey_mean": mean,
        "grey_sd": sd,
        "faults": faults,
    }


def mutual_pairs(a: np.ndarray, b: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Pairs of points that are each other's nearest within a radius, as indices into a and b.

    Args:
        a: (n, 2) array of positions.
        b: (m, 2) array of positions in the same units.
        radius: Largest distance, inclusive.

    Returns:
        Two int arrays of equal length, empty when either input is.
    """
    if len(a) == 0 or len(b) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    distance, nearest_b = cKDTree(b).query(a)
    _, nearest_a = cKDTree(a).query(b)
    index = np.nonzero((nearest_a[nearest_b] == np.arange(len(a))) & (distance <= radius))[0]
    return index, nearest_b[index]


def print_offset(sheets: Iterable[tuple[np.ndarray, np.ndarray]], radius_m: float) -> tuple[tuple[float, float], int, float]:
    """The shift from printed report points to water centroids, one for all sheets together.

    Starting from no shift, the points are moved by the median displacement of the mutual_pairs
    over all sheets, until the shift changes by less than 0.05 m in both directions.

    Args:
        sheets: Per sheet, the printed points and the water centroids, both (n, 2) easting and
            northing.
        radius_m: Pairing radius.

    Returns:
        The shift (east, north) in metres, the number of pairs at it, and their median distance.

    Raises:
        ValueError: If there are no pairs or the shift does not settle within 50 steps.
    """
    sheets = list(sheets)
    offset = np.zeros(2)
    for _ in range(50):
        moves = []
        for printed, water in sheets:
            i, j = mutual_pairs(printed + offset, water, radius_m)
            moves.append(water[j] - printed[i] - offset)
        moves = np.concatenate(moves) if moves else np.zeros((0, 2))
        if len(moves) == 0:
            raise ValueError("no printed point has a water surface within the radius")
        step = np.median(moves, axis=0)
        if np.abs(step).max() < 0.05:
            return (float(offset[0]), float(offset[1])), len(moves), float(np.median(np.hypot(*moves.T)))
        offset = offset + step
    raise ValueError("the shift does not settle")
