"""Per-sheet training data: the photo mosaic, a mask of the sheet, and its reference points in pixels."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from affine import Affine
from rasterio.features import rasterize

from skanska_smavatten.evaluation import measure_offset
from skanska_smavatten.geo import RT90, SWEREF99TM, require_metre_grid, sheet_bbox_sweref, sheet_bounds_rt90, transform
from skanska_smavatten.imagery import load_window
from skanska_smavatten.reference import OFFSET_M, load_points

MARGIN_M = 128
MIN_OFFSET_PAIRS = 10


@dataclass(frozen=True)
class SheetData:
    """One sheet ready for training or prediction.

    Attributes:
        sheet: Economic map sheet code.
        image: uint8 mosaic, 0 where there is no photo. Shape (rows, cols) at 1 m, covering the
            sheet's SWEREF 99 TM bounding box plus MARGIN_M on every side.
        mask: True inside the sheet where there is a photo; labels exist only there. Boolean,
            same shape as image.
        transform: Pixel to SWEREF 99 TM affine transform, mapping (col, row) to (easting,
            northing) in metres.
        points: Reference points as (row, col) pixel coordinates, offset applied. Float array of
            shape (n, 2), with integer values at pixel centres; it may include points outside
            the mask.
        offset_m: Offset (east, north) in metres added to the printed points.
        offset_measured: True if offset_m was measured on this sheet, False if it is the frozen
            OFFSET_M.
    """

    sheet: str
    image: np.ndarray
    mask: np.ndarray
    transform: Affine
    points: np.ndarray
    offset_m: tuple[float, float]
    offset_measured: bool


def sheet_polygon_sweref(sheet: str, per_edge: int = 20) -> list[tuple[float, float]]:
    """The RT90 sheet outline in SWEREF 99 TM, densified so curved edges stay accurate.

    Args:
        sheet: Economic map sheet code.
        per_edge: Vertices per edge, counting the corner it starts from.

    Returns:
        Closed ring of 4 * per_edge + 1 (easting, northing) vertices in metres, counter-clockwise
        from the south-west corner, the last vertex repeating the first.
    """
    w, s, e, n = sheet_bounds_rt90(sheet)
    t = np.linspace(0, 1, per_edge, endpoint=False)
    ring = (
        [(w + (e - w) * f, s) for f in t]
        + [(e, s + (n - s) * f) for f in t]
        + [(e - (e - w) * f, n) for f in t]
        + [(w, n - (n - s) * f) for f in t]
    )
    pts = [transform(x, y, RT90, SWEREF99TM) for x, y in ring]
    return [*pts, pts[0]]


def sheet_mask(sheet: str, shape: tuple[int, int], tr: Affine) -> np.ndarray:
    """Boolean raster, True for pixels whose centre lies inside the sheet.

    Args:
        sheet: Economic map sheet code.
        shape: (rows, cols) of the raster.
        tr: Affine transform from (col, row) pixel coordinates to SWEREF 99 TM.

    Returns:
        Boolean array of the given shape.
    """
    poly = {"type": "Polygon", "coordinates": [sheet_polygon_sweref(sheet)]}
    return rasterize([(poly, 1)], out_shape=shape, transform=tr, fill=0, dtype="uint8").astype(bool)


def candidate_positions(candidates_csv: Path, min_area_m2: float = 25) -> np.ndarray:
    """Dark candidates from the baseline as an (n, 2) SWEREF array, for measuring the offset.

    Args:
        candidates_csv: candidates.csv written by pipeline/03_baseline.py.
        min_area_m2: Candidates smaller than this are left out, whatever else they pass or fail.

    Returns:
        (n, 2) array of SWEREF 99 TM easting, northing in metres; (0, 2) when none qualify.
    """
    with candidates_csv.open(encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if float(r["area_m2"]) >= min_area_m2]
    return np.array([(float(r["easting"]), float(r["northing"])) for r in rows]).reshape(-1, 2)


def world_to_pixels(world: np.ndarray, tr: Affine) -> np.ndarray:
    """SWEREF 99 TM positions as (row, col) pixel coordinates, with integer values at pixel centres.

    Args:
        world: (n, 2) array of easting, northing in metres.
        tr: Affine transform from (col, row) pixel coordinates to SWEREF 99 TM.

    Returns:
        (n, 2) float array of (row, col); (0, 2) when world is empty.
    """
    inv = ~tr
    cols, rows = inv @ (world[:, 0], world[:, 1]) if len(world) else (np.zeros(0), np.zeros(0))
    return np.stack([np.asarray(rows) - 0.5, np.asarray(cols) - 0.5], axis=1).reshape(-1, 2)


def prepare_sheet(
    sheet: str, tif_dir: Path, points_csv: Path, candidates_csv: Path | None, epoch: str = "1940"
) -> SheetData:
    """Loads one sheet. With candidates_csv the offset is measured on the sheet; without, it is frozen.

    A measured offset is used only when measure_offset finds one from at least
    MIN_OFFSET_PAIRS pairs; otherwise the frozen OFFSET_M is kept.

    Args:
        sheet: Economic map sheet code.
        tif_dir: Directory holding the tile GeoTIFFs.
        points_csv: Reference points CSV written by pipeline/02_extract_reference.py.
        candidates_csv: The sheet's baseline candidates.csv, or None to keep the frozen offset.
        epoch: Reference epoch, '1940', '1980' or '2000'.

    Returns:
        The sheet's mosaic, mask, transform, reference points in pixels and offset.
    """
    img, tr = load_window(tif_dir, sheet_bbox_sweref(sheet, margin_m=MARGIN_M))
    raw = load_points(points_csv, sheet, epoch, apply_offset=False)
    offset, measured = OFFSET_M, False
    if candidates_csv is not None:
        found, pairs = measure_offset(raw, candidate_positions(candidates_csv))
        if found is not None and pairs >= MIN_OFFSET_PAIRS:
            offset, measured = found, True
    pixels = world_to_pixels(raw + np.array(offset), tr)
    mask = sheet_mask(sheet, img.shape, tr) & (img > 0)
    return SheetData(sheet, img, mask, tr, pixels, (float(offset[0]), float(offset[1])), measured)


def save_sheet(data: SheetData, path: Path) -> None:
    """Writes a sheet to an uncompressed .npz file that load_sheet reads back.

    The transform is stored as its first six coefficients (a, b, c, d, e, f).

    Args:
        data: Sheet to write.
        path: Output file; missing parent directories are created, and numpy appends .npz
            if the name lacks it.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        image=data.image,
        mask=data.mask,
        transform=np.array(data.transform)[:6],
        points=data.points,
        offset_m=np.array(data.offset_m),
        offset_measured=np.array(data.offset_measured),
        sheet=np.array(data.sheet),
    )


def load_sheet(path: Path) -> SheetData:
    """Reads a sheet written by save_sheet.

    Args:
        path: The .npz file.

    Returns:
        The sheet as it was saved.

    Raises:
        ValueError: If the sheet is not north-up at 1 m per pixel.
    """
    z = np.load(path)
    grid = Affine(*z["transform"])
    require_metre_grid(grid, str(z["sheet"]))
    return SheetData(
        sheet=str(z["sheet"]),
        image=z["image"],
        mask=z["mask"],
        transform=grid,
        points=z["points"],
        offset_m=(float(z["offset_m"][0]), float(z["offset_m"][1])),
        offset_measured=bool(z["offset_measured"]),
    )


def split_sheets(config: Path, roles: tuple[str, ...] | None = None) -> list[str]:
    """Sheet codes of the given roles in a model configuration.

    Args:
        config: A model configuration such as config/model.yaml, with a `split` mapping of role to
            sheet codes. A role may also hold a list of lists, as development_folds does in
            config/model_v2.yaml.
        roles: Roles to include, such as ("train", "validation", "test"); None for every role.

    Returns:
        The sheet codes in configuration order, each once.

    Raises:
        KeyError: If a role is not in the configuration's split.
    """
    split = yaml.safe_load(config.read_text(encoding="utf-8"))["split"]
    codes = []
    for role in split if roles is None else roles:
        for item in split[role]:
            codes.extend(item if isinstance(item, list) else [item])
    return list(dict.fromkeys(codes))
