"""Rule-based baseline: dark, smooth, compact, sharp-edged objects in 1940s aerial photos.

No training. Every dark object is measured and kept as a candidate with the names of the filters
it fails, so the effect of each threshold can be inspected afterwards.
"""

import math
from itertools import pairwise
from pathlib import Path

import numpy as np
from affine import Affine
from PIL import Image, ImageDraw
from pydantic import BaseModel, ConfigDict, Field
from rasterio.transform import xy
from scipy import ndimage as ndi
from skimage import measure, morphology

from skanska_smavatten.geo import inside_sheet

SIZE_CLASSES_HA = [0, 0.1, 0.3, 1, 2, 4, 10, 50]
MARGIN_M = 150


class BaselineConfig(BaseModel):
    """Thresholds and filter sizes for the baseline, read from config/baseline.yaml.

    Sizes in metres are applied as pixel counts, which holds because load_window accepts only 1 m tiles.
    Grey levels are on the photos' 0-255 scale.

    Attributes:
        background_sigma_m: Standard deviation of the Gaussian that estimates the background.
        dark_k: A pixel is a candidate when it is darker than the background by more than this
            many robust noise standard deviations.
        texture_window_m: Side of the square window for the local standard deviation.
        min_area_m2: Smallest accepted area. Regions under half of it are not measured at all.
        max_area_m2: Largest accepted area.
        min_solidity: Smallest accepted ratio of area to convex hull area.
        min_circularity: Smallest accepted 4 pi A / P^2, with A the area and P the perimeter.
        max_elongation: Largest accepted ratio of major to minor axis length.
        min_contrast: Smallest accepted grey-level step from the surroundings (2-6 m out) to
            the object.
        max_texture: Largest accepted mean local standard deviation inside the object.
        min_edge: Smallest accepted mean gradient on the boundary ring, relative to the median
            gradient over all pixels with a photo.
        min_surround_grey: Smallest accepted mean grey level 3-15 m around the object.
        max_surround_texture: Largest accepted mean local standard deviation 3-15 m around the
            object.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    background_sigma_m: float = Field(gt=0)
    dark_k: float = Field(gt=0)
    texture_window_m: int = Field(ge=3)
    min_area_m2: float = Field(gt=0)
    max_area_m2: float = Field(gt=0)
    min_solidity: float = Field(ge=0, le=1)
    min_circularity: float = Field(ge=0, le=1)
    max_elongation: float = Field(ge=1)
    min_contrast: float
    max_texture: float
    min_edge: float
    min_surround_grey: float
    max_surround_texture: float


class Candidate(BaseModel):
    """One dark object found by detect, with its features and the filters it fails.

    Attributes:
        id: The object's label in the label image returned by detect.
        easting: SWEREF 99 TM easting of the object's centroid, in metres.
        northing: SWEREF 99 TM northing of the object's centroid, in metres.
        area_m2: Area as a pixel count, which is square metres at 1 m resolution.
        solidity: Ratio of area to convex hull area.
        circularity: 4 pi A / P^2, capped at 1.
        elongation: Ratio of major to minor axis length, with the minor axis at least 1 pixel.
        contrast: Mean grey level 2-6 m outside the object, excluding other dark objects, minus
            the mean grey level inside it; 0.0 when that ring is empty.
        texture: Mean local standard deviation over the object eroded by one pixel, or over the
            whole object when erosion leaves nothing.
        edge: Mean gradient magnitude on the ring up to 2 pixels outside the object, relative to
            the median over all pixels with a photo; 0.0 when the ring is empty.
        surround_grey: Mean grey level 3-15 m around the object; 0.0 when that annulus is empty.
        surround_texture: Mean local standard deviation 3-15 m around the object; 99.0 when that
            annulus is empty.
        inside_sheet: Whether the centroid lies inside the RT90 sheet.
        accepted: True when the candidate fails no filter.
        reasons: Names of the failed filters joined by ';', empty when accepted.
    """

    model_config = ConfigDict(frozen=True)

    id: int
    easting: float
    northing: float
    area_m2: float
    solidity: float
    circularity: float
    elongation: float
    contrast: float
    texture: float
    edge: float
    surround_grey: float
    surround_texture: float
    inside_sheet: bool
    accepted: bool
    reasons: str


def local_std(img: np.ndarray, size: int) -> np.ndarray:
    """Standard deviation in a size x size window.

    Args:
        img: 2-D float image.
        size: Window side in pixels.

    Returns:
        Array of the same shape as img with the local standard deviation at each pixel.
    """
    mean = ndi.uniform_filter(img, size)
    mean_sq = ndi.uniform_filter(img * img, size)
    return np.sqrt(np.clip(mean_sq - mean * mean, 0, None))


def reject_reasons(c: dict, cfg: BaselineConfig) -> list[str]:
    """Names of the filters a candidate's features fail; empty when it is accepted.

    Args:
        c: Feature values keyed as the Candidate fields area_m2, solidity, circularity,
            elongation, contrast, texture, edge, surround_grey and surround_texture.
        cfg: Thresholds to test against.

    Returns:
        Failed filter names in a fixed order, drawn from small, large, solidity, circularity,
        elongation, contrast, texture, edge, surround_grey and surround_texture.
    """
    checks = [
        (c["area_m2"] < cfg.min_area_m2, "small"),
        (c["area_m2"] > cfg.max_area_m2, "large"),
        (c["solidity"] < cfg.min_solidity, "solidity"),
        (c["circularity"] < cfg.min_circularity, "circularity"),
        (c["elongation"] > cfg.max_elongation, "elongation"),
        (c["contrast"] < cfg.min_contrast, "contrast"),
        (c["texture"] > cfg.max_texture, "texture"),
        (c["edge"] < cfg.min_edge, "edge"),
        (c["surround_grey"] < cfg.min_surround_grey, "surround_grey"),
        (c["surround_texture"] > cfg.max_surround_texture, "surround_texture"),
    ]
    return [name for failed, name in checks if failed]


def detect(
    img_u8: np.ndarray, transform: Affine, sheet: str, cfg: BaselineConfig
) -> tuple[list[Candidate], np.ndarray, float]:
    """Finds dark objects and measures them.

    Darkness is the Gaussian background minus the image. Pixels darker than dark_k robust noise
    levels are cleaned with an opening and hole filling, then grouped into objects with
    8-connectivity.

    Args:
        img_u8: (rows, cols) uint8 photo mosaic at 1 m, 0 where there is no photo.
        transform: Affine transform from (col, row) pixel coordinates to SWEREF 99 TM.
        sheet: Economic map sheet code, used to set Candidate.inside_sheet.
        cfg: Filter sizes and thresholds.

    Returns:
        Candidates (accepted or not), the label image, and the robust noise level. Candidates
        cover every object of at least half cfg.min_area_m2, inside the sheet or not. The label
        image has the shape of img_u8, 0 for background and Candidate.id for each object. The
        noise level is 1.4826 times the median absolute deviation of the darkness over pixels
        with a photo, in grey levels.
    """
    img = img_u8.astype(np.float32)
    valid = img_u8 > 0
    background = ndi.gaussian_filter(img, cfg.background_sigma_m)
    dark = background - img
    dv = dark[valid]
    noise = 1.4826 * float(np.median(np.abs(dv - np.median(dv))))
    texture = local_std(img, cfg.texture_window_m)
    grad = ndi.gaussian_gradient_magnitude(img, 1.0)
    grad_ref = float(np.median(grad[valid]))

    mask = (dark > cfg.dark_k * noise) & valid
    mask = morphology.opening(mask, morphology.disk(1))
    mask = ndi.binary_fill_holes(mask)
    labels = measure.label(mask, connectivity=2)
    regions = measure.regionprops(labels)

    candidates: list[Candidate] = []
    for r in regions:
        if r.area < cfg.min_area_m2 / 2:
            continue
        minr, minc, maxr, maxc = r.bbox
        pad = 18
        r0, c0 = max(minr - pad, 0), max(minc - pad, 0)
        r1, c1 = min(maxr + pad, img.shape[0]), min(maxc + pad, img.shape[1])
        obj = labels[r0:r1, c0:c1] == r.label
        ring = ndi.binary_dilation(obj, morphology.disk(2)) & ~obj
        grown = ndi.binary_dilation(obj, morphology.disk(6))
        outer = grown & ~ndi.binary_dilation(obj, morphology.disk(2)) & (labels[r0:r1, c0:c1] == 0)
        core = ndi.binary_erosion(obj, morphology.disk(1))
        annulus = ndi.binary_dilation(obj, morphology.disk(15)) & ~ndi.binary_dilation(obj, morphology.disk(3))
        if not core.any():
            core = obj
        perimeter = max(r.perimeter, 1.0)
        minor = max(r.axis_minor_length, 1.0)
        row, col = r.centroid
        e, n = xy(transform, row, col)
        feats = {
            "area_m2": float(r.area),
            "solidity": float(r.solidity),
            "circularity": float(min(4 * math.pi * r.area / perimeter**2, 1.0)),
            "elongation": float(r.axis_major_length / minor),
            # step in grey levels between the surroundings (2-6 m out) and the object
            "contrast": float(img[r0:r1, c0:c1][outer].mean() - img[r0:r1, c0:c1][obj].mean()) if outer.any() else 0.0,
            "texture": float(texture[r0:r1, c0:c1][core].mean()),
            "edge": float(grad[r0:r1, c0:c1][ring].mean() / grad_ref) if ring.any() else 0.0,
            # surroundings 3-15 m out: open fields are bright and smooth, woods and hedges are not
            "surround_grey": float(img[r0:r1, c0:c1][annulus].mean()) if annulus.any() else 0.0,
            "surround_texture": float(texture[r0:r1, c0:c1][annulus].mean()) if annulus.any() else 99.0,
        }
        reasons = reject_reasons(feats, cfg)
        candidates.append(
            Candidate(
                id=int(r.label),
                easting=float(e),
                northing=float(n),
                inside_sheet=inside_sheet(sheet, e, n),
                accepted=not reasons,
                reasons=";".join(reasons),
                **feats,
            )
        )
    return candidates, labels, noise


def size_class(area_m2: float) -> str:
    """The 2005 report's size class for an area, e.g. '0-0.1 ha'.

    Args:
        area_m2: Area in square metres.

    Returns:
        The class label, lower bound inclusive and upper bound exclusive; '>50 ha' for 50 ha
        and above.
    """
    ha = area_m2 / 10_000
    for lo, hi in pairwise(SIZE_CLASSES_HA):
        if lo <= ha < hi:
            return f"{lo}-{hi} ha"
    return ">50 ha"


def write_chips(
    path: Path,
    img: np.ndarray,
    transform: Affine,
    labels: np.ndarray,
    items: list[Candidate],
    size: int = 80,
    per_row: int = 10,
) -> None:
    """Writes a contact sheet of square chips centred on candidates, outlined in white.

    Each chip is captioned with the candidate's id and area in square metres. Chips near the
    image edge are cut short rather than padded.

    Args:
        path: Output image file; the format follows the extension.
        img: (rows, cols) uint8 photo mosaic the candidates were detected in.
        transform: Affine transform from (col, row) pixel coordinates to SWEREF 99 TM.
        labels: Label image returned by detect for the same mosaic.
        items: Candidates to show, in order.
        size: Chip side in pixels.
        per_row: Chips per row of the contact sheet.
    """
    inv = ~transform
    rows = math.ceil(len(items) / per_row) or 1
    sheet = Image.new("L", (per_row * (size + 4), rows * (size + 16)), 255)
    draw_sheet = ImageDraw.Draw(sheet)
    for i, c in enumerate(items):
        col, row = inv * (c.easting, c.northing)
        r, q = int(row), int(col)
        half = size // 2
        r0, q0 = max(r - half, 0), max(q - half, 0)
        chip = img[r0 : r0 + size, q0 : q0 + size]
        lab = labels[r0 : r0 + size, q0 : q0 + size] == c.id
        outline = lab & ~ndi.binary_erosion(lab)
        rgb = np.array(chip, dtype=np.uint8)
        rgb[outline] = 255
        x, y = (i % per_row) * (size + 4), (i // per_row) * (size + 16)
        sheet.paste(Image.fromarray(rgb), (x, y + 14))
        draw_sheet.text((x, y), f"{c.id} {int(c.area_m2)}", fill=0)
    sheet.save(path)
