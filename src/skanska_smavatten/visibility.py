"""The sample, crops and agreement measures of the visibility check (docs/visibility_protocol.md).

The check asks how many report points that model 2 missed can be seen in the 1940s photograph
at all. Points are classed by today's forest around them, drawn with a fixed seed and shown as
crops of the photograph in which nothing tells the rater which group a point belongs to.
"""

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

GROUPS = ("missed", "found", "random")
FOREST_CLASSES = ("open", "edge", "woodland")
VISIBILITY = ("visible", "possible", "not visible")
SETTINGS = ("open field", "woodland canopy", "woodland edge", "farmyard", "wet ground", "open water")
READINGS = ("photograph", "both", "other source")


@dataclass(frozen=True)
class Candidate:
    """A point that may be drawn into the sample.

    Attributes:
        sheet: Economic map sheet code.
        row: Pixel row on the prepared sheet, at 1 m.
        col: Pixel column on the prepared sheet.
        group: missed, found or random.
        forest_share: Share of the disc around the point that is forest today, out to the
            radius in config/visibility.yaml.
    """

    sheet: str
    row: int
    col: int
    group: str
    forest_share: float


def disc_offsets(radius: int) -> np.ndarray:
    """(row, col) offsets of the pixel centres within radius of a pixel centre, the centre included."""
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    keep = yy**2 + xx**2 <= radius**2
    return np.stack([yy[keep], xx[keep]], axis=1)


def disc_share(raster: np.ndarray, row: int, col: int, radius: int) -> float:
    """Share of the pixels within radius of (row, col) that are non-zero in raster.

    Pixels of the disc that fall outside the raster count as zero.

    Args:
        raster: 2-D array, such as forest burnt onto a sheet's grid.
        row: Row of the disc's centre pixel.
        col: Column of the disc's centre pixel.
        radius: Radius in pixels; a pixel belongs to the disc when its centre lies within it.

    Returns:
        A share between 0 and 1.
    """
    offsets = disc_offsets(radius) + np.array([row, col])
    inside = (offsets >= 0).all(axis=1) & (offsets < np.array(raster.shape)).all(axis=1)
    rr, cc = offsets[inside].T
    return float(np.count_nonzero(raster[rr, cc]) / len(offsets))


def forest_class(share: float, open_below: float, woodland_from: float) -> str:
    """open below open_below, woodland from woodland_from, and edge in between.

    Args:
        share: Forest share around a point, between 0 and 1.
        open_below: Shares below this are open.
        woodland_from: Shares at or above this are woodland.

    Returns:
        One of FOREST_CLASSES.

    Raises:
        ValueError: If the limits are not 0 < open_below < woodland_from <= 1.
    """
    if not 0 < open_below < woodland_from <= 1:
        raise ValueError(f"need 0 < open_below < woodland_from <= 1, got {open_below} and {woodland_from}")
    if share < open_below:
        return "open"
    return "woodland" if share >= woodland_from else "edge"


def crop_fits(row: int, col: int, half: int, shape: tuple[int, int]) -> bool:
    """Whether the square of half pixels on every side of (row, col) lies wholly inside a raster of shape."""
    return half <= row < shape[0] - half and half <= col < shape[1] - half


def allowed_random(
    mask: np.ndarray, points: np.ndarray, water: np.ndarray, min_point_distance: float, min_water_distance: float, half: int
) -> np.ndarray:
    """The pixels from which random points may be drawn.

    A pixel is allowed when it lies in the mask, its crop fits the raster, no report point lies
    within min_point_distance of it, and no water pixel lies within min_water_distance of it.
    Distances are measured between pixel centres.

    Args:
        mask: 2-D boolean sheet mask.
        points: (n, 2) array of (row, col) report points, which may be fractional and may lie
            outside the mask or the raster. Distances are measured from these exact positions.
        water: 2-D array of the same shape, non-zero where a pixel centre lies in water.
        min_point_distance: Pixels closer than this to a report point are left out.
        min_water_distance: Pixels at this distance from a water pixel or closer are left out.
        half: The crop around an allowed pixel reaches this many pixels on every side.

    Returns:
        2-D boolean array of the allowed pixels.
    """
    allowed = mask.copy()
    if half > 0:
        allowed[:half] = allowed[-half:] = False
        allowed[:, :half] = allowed[:, -half:] = False
    for r, c in np.asarray(points, dtype=float).reshape(-1, 2):
        r0 = max(0, math.floor(r - min_point_distance))
        r1 = min(mask.shape[0], math.ceil(r + min_point_distance) + 1)
        c0 = max(0, math.floor(c - min_point_distance))
        c1 = min(mask.shape[1], math.ceil(c + min_point_distance) + 1)
        if r0 < r1 and c0 < c1:
            yy, xx = np.ogrid[r0:r1, c0:c1]
            allowed[r0:r1, c0:c1] &= np.hypot(yy - r, xx - c) >= min_point_distance
    if np.any(water):
        allowed &= distance_transform_edt(water == 0) > min_water_distance
    return allowed


def random_pool(allowed: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    """count allowed pixels drawn uniformly without replacement.

    Args:
        allowed: 2-D boolean array, as allowed_random returns.
        count: Number of pixels to draw.
        rng: The generator to draw from.

    Returns:
        (count, 2) int array of (row, col), in the order drawn.

    Raises:
        ValueError: If fewer than count pixels are allowed.
    """
    flat = np.flatnonzero(allowed)
    if len(flat) < count:
        raise ValueError(f"{count} random points to draw from {len(flat)} allowed pixels")
    chosen = flat[rng.choice(len(flat), size=count, replace=False)]
    return np.stack(np.unravel_index(chosen, allowed.shape), axis=1).astype(int).reshape(-1, 2)


def draw(candidates: list[Candidate], count: int, rng: np.random.Generator) -> list[Candidate]:
    """count candidates drawn without replacement, from the candidates sorted by sheet, row and column.

    Args:
        candidates: The candidates of one stratum, in any order.
        count: Number to draw.
        rng: The generator to draw from.

    Returns:
        The drawn candidates, in the order drawn.

    Raises:
        ValueError: If there are fewer candidates than count.
    """
    if len(candidates) < count:
        raise ValueError(f"{count} to draw from {len(candidates)} candidates")
    ordered = sorted(candidates, key=lambda c: (c.sheet, c.row, c.col))
    return [ordered[i] for i in rng.choice(len(ordered), size=count, replace=False)]


def render_crop(image: np.ndarray, row: int, col: int, half: int, scale: int, ring_radius: float) -> np.ndarray:
    """The crop around a point, plain on the left and with a ring around the point on the right.

    Args:
        image: 2-D uint8 photograph.
        row: Row of the point.
        col: Column of the point.
        half: The crop reaches this many pixels on every side of the point, so it is 2 * half + 1 wide.
        scale: Each pixel becomes a scale × scale block.
        ring_radius: Radius of the ring in pixels of the photograph.

    Returns:
        (side, 2 * side + gap, 3) uint8 RGB array, side = (2 * half + 1) * scale; the panels are
        separated by a white gap of scale pixels.

    Raises:
        ValueError: If the crop does not fit the image.
    """
    if not crop_fits(row, col, half, image.shape):
        raise ValueError(f"the crop around ({row}, {col}) does not fit an image of shape {image.shape}")
    crop = image[row - half : row + half + 1, col - half : col + half + 1]
    big = np.repeat(np.repeat(crop, scale, axis=0), scale, axis=1)
    plain = np.repeat(big[:, :, None], 3, axis=2)
    marked = plain.copy()
    side = big.shape[0]
    centre = (side - 1) / 2
    yy, xx = np.mgrid[0:side, 0:side]
    distance = np.hypot(yy - centre, xx - centre)
    ring = np.abs(distance - ring_radius * scale) <= max(1.0, scale / 2)
    marked[ring] = (255, 40, 40)
    gap = np.full((side, scale, 3), 255, dtype=np.uint8)
    return np.concatenate([plain, gap, marked], axis=1)


def cohen_kappa(first: list[str], second: list[str], labels: tuple[str, ...]) -> float | None:
    """Cohen's kappa of two raters over the same items.

    Args:
        first: One rater's labels.
        second: The other rater's labels, item by item.
        labels: Every label either rater may give.

    Returns:
        Kappa, or None when the agreement expected by chance is 1, where kappa is undefined.

    Raises:
        ValueError: If the lists differ in length, are empty, or hold a label outside labels.
    """
    if len(first) != len(second) or not first:
        raise ValueError(f"need two equally long, non-empty lists, got {len(first)} and {len(second)}")
    unknown = (set(first) | set(second)) - set(labels)
    if unknown:
        raise ValueError(f"labels outside {labels}: {sorted(unknown)}")
    n = len(first)
    observed = sum(a == b for a, b in zip(first, second, strict=True)) / n
    expected = sum((first.count(label) / n) * (second.count(label) / n) for label in labels)
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


def wilson_interval(successes: int, total: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval of a binomial share, 95 % by default.

    Args:
        successes: Number of items with the property.
        total: Number of items.
        z: Standard normal quantile of the interval.

    Returns:
        (low, high) between 0 and 1.

    Raises:
        ValueError: If total is not positive or successes lies outside 0 to total.
    """
    if total <= 0 or not 0 <= successes <= total:
        raise ValueError(f"need 0 <= successes <= total and total > 0, got {successes} of {total}")
    p = successes / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return max(0.0, centre - margin), min(1.0, centre + margin)


def share_by_class(classes: list[str], flags: np.ndarray) -> dict[str, dict]:
    """The share of flagged points in each forest class and in all together, with Wilson 95 % intervals.

    Args:
        classes: Each point's forest class, one of FOREST_CLASSES.
        flags: Each point's flag, in the same order.

    Returns:
        {class: {"points": n, "flagged": k, "share": k / n, "low": ..., "high": ...}} for each of
        FOREST_CLASSES and "all"; share, low and high are None when a class has no points.
    """
    flags = np.asarray(flags, dtype=bool)
    if len(classes) != len(flags) or set(classes) - set(FOREST_CLASSES):
        raise ValueError("need one forest class from FOREST_CLASSES per flag")
    out = {}
    for name in (*FOREST_CLASSES, "all"):
        picked = flags if name == "all" else flags[np.array([c == name for c in classes], dtype=bool)]
        n, k = len(picked), int(picked.sum())
        low, high = wilson_interval(k, n) if n else (None, None)
        out[name] = {"points": n, "flagged": k, "share": k / n if n else None, "low": low, "high": high}
    return out


def reading(low: float, high: float, share: float, photograph_from: float, other_source_below: float) -> tuple[str, bool]:
    """The protocol's reading of one forest class, and whether its interval keeps to that reading.

    Args:
        low: Lower end of the 95 % interval of the share of missed points rated visible.
        high: Upper end of the interval.
        share: The share itself.
        photograph_from: From this share the reading is photograph.
        other_source_below: Below this share the reading is other source; in between it is both.

    Returns:
        The reading, one of READINGS, and True when the whole interval falls in the same band.

    Raises:
        ValueError: If the cut-offs are not 0 < other_source_below < photograph_from <= 1.
    """
    if not 0 < other_source_below < photograph_from <= 1:
        raise ValueError(f"need 0 < other_source_below < photograph_from <= 1, got {other_source_below}, {photograph_from}")
    if share >= photograph_from:
        return "photograph", low >= photograph_from
    if share < other_source_below:
        return "other source", high < other_source_below
    return "both", low >= other_source_below and high < photograph_from


def read_ratings(path: Path, expected: set[str], complete: bool) -> dict[str, dict[str, str]]:
    """One rater's ratings by crop id.

    Args:
        path: CSV with the columns id, visibility and setting.
        expected: The crop ids this rater rates.
        complete: Whether every expected id must be rated.

    Returns:
        {id: {"visibility": ..., "setting": ...}}.

    Raises:
        SystemExit: If an id is rated twice or is not expected, an expected id is missing while
            complete is set, or a rating is not one of the protocol's levels.
    """
    ratings: dict[str, dict[str, str]] = {}
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            crop_id = row["id"].strip()
            if crop_id in ratings:
                raise SystemExit(f"{path}: {crop_id} is rated twice")
            visibility, setting = row["visibility"].strip(), row["setting"].strip()
            if visibility not in VISIBILITY or setting not in SETTINGS:
                raise SystemExit(f"{path}: {crop_id} has visibility {visibility!r} and setting {setting!r}")
            ratings[crop_id] = {"visibility": visibility, "setting": setting}
    extra = sorted(set(ratings) - expected)
    missing = sorted(expected - set(ratings))
    if extra or (complete and missing):
        raise SystemExit(f"{path}: missing {missing}, not in the sample {extra}")
    return ratings
