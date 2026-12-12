"""Per-sheet training data: the photo mosaic, a mask of the sheet, and its reference points in pixels."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from affine import Affine
from rasterio.features import rasterize

from skanska_smavatten.evaluation import measure_offset
from skanska_smavatten.geo import RT90, SWEREF99TM, sheet_bbox_sweref, sheet_bounds_rt90, transform
from skanska_smavatten.imagery import load_window
from skanska_smavatten.reference import OFFSET_M, load_points

MARGIN_M = 128
MIN_OFFSET_PAIRS = 10


@dataclass(frozen=True)
class SheetData:
    """One sheet ready for training or prediction.

    Attributes:
        sheet: Economic map sheet code.
        image: uint8 mosaic, 0 where there is no photo.
        mask: True inside the sheet where there is a photo; labels exist only there.
        transform: Pixel to SWEREF 99 TM affine transform.
        points: Reference points as (row, col) pixel coordinates, offset applied.
        offset_m: Offset applied to the printed points, and whether it was measured on this sheet.
    """

    sheet: str
    image: np.ndarray
    mask: np.ndarray
    transform: Affine
    points: np.ndarray
    offset_m: tuple[float, float]
    offset_measured: bool


def sheet_polygon_sweref(sheet: str, per_edge: int = 20) -> list[tuple[float, float]]:
    """The RT90 sheet outline in SWEREF 99 TM, densified so curved edges stay accurate."""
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
    """Boolean raster, True for pixels whose centre lies inside the sheet."""
    poly = {"type": "Polygon", "coordinates": [sheet_polygon_sweref(sheet)]}
    return rasterize([(poly, 1)], out_shape=shape, transform=tr, fill=0, dtype="uint8").astype(bool)


def candidate_positions(candidates_csv: Path, min_area_m2: float = 25) -> np.ndarray:
    """Dark candidates from the baseline as an (n, 2) SWEREF array, for measuring the offset."""
    with candidates_csv.open(encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if float(r["area_m2"]) >= min_area_m2]
    return np.array([(float(r["easting"]), float(r["northing"])) for r in rows]).reshape(-1, 2)


def prepare_sheet(
    sheet: str, tif_dir: Path, points_csv: Path, candidates_csv: Path | None, epoch: str = "1940"
) -> SheetData:
    """Loads one sheet. With candidates_csv the offset is measured on the sheet; without, it is frozen."""
    img, tr = load_window(tif_dir, sheet_bbox_sweref(sheet, margin_m=MARGIN_M))
    raw = load_points(points_csv, sheet, epoch, apply_offset=False)
    offset, measured = OFFSET_M, False
    if candidates_csv is not None:
        found, pairs = measure_offset(raw, candidate_positions(candidates_csv))
        if found is not None and pairs >= MIN_OFFSET_PAIRS:
            offset, measured = found, True
    world = raw + np.array(offset)
    inv = ~tr
    cols, rows = inv * (world[:, 0], world[:, 1]) if len(world) else (np.zeros(0), np.zeros(0))
    pixels = np.stack([np.asarray(rows) - 0.5, np.asarray(cols) - 0.5], axis=1).reshape(-1, 2)
    mask = sheet_mask(sheet, img.shape, tr) & (img > 0)
    return SheetData(sheet, img, mask, tr, pixels, (float(offset[0]), float(offset[1])), measured)


def save_sheet(data: SheetData, path: Path) -> None:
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
    z = np.load(path)
    return SheetData(
        sheet=str(z["sheet"]),
        image=z["image"],
        mask=z["mask"],
        transform=Affine(*z["transform"]),
        points=z["points"],
        offset_m=(float(z["offset_m"][0]), float(z["offset_m"][1])),
        offset_measured=bool(z["offset_measured"]),
    )
