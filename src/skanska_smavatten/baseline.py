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
    """Standard deviation in a size x size window."""
    mean = ndi.uniform_filter(img, size)
    mean_sq = ndi.uniform_filter(img * img, size)
    return np.sqrt(np.clip(mean_sq - mean * mean, 0, None))


def reject_reasons(c: dict, cfg: BaselineConfig) -> list[str]:
    """Names of the filters a candidate's features fail; empty when it is accepted."""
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

    Returns:
        Candidates (accepted or not), the label image, and the robust noise level.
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
    """The 2005 report's size class for an area, e.g. '0-0.1 ha'."""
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
    """Writes a contact sheet of square chips centred on candidates, outlined in white."""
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
