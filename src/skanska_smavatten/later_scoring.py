"""Measures and reading rules of the test on later photographs (docs/later_photos_protocol.md).

Every measure is computed from one row per sheet. The bootstrap draws whole sheets, so a
measure takes the per-sheet arrays and an index array of drawn sheets, and returns one value
per draw. The point estimate is the same measure with each sheet drawn once.
"""

from collections.abc import Callable

import numpy as np
from pydantic import BaseModel, ConfigDict

from skanska_smavatten.later_photos import mutual_pairs
from skanska_smavatten.relief import lowest_within
from skanska_smavatten.sheets import SheetData


class Estimate(BaseModel):
    """A measure with its bootstrap interval.

    Attributes:
        value: The measure over the sheets.
        low: Lower end of the percentile interval.
        high: Upper end of the percentile interval.
    """

    model_config = ConfigDict(frozen=True)

    value: float
    low: float
    high: float


def draw_sheets(n: int, samples: int, seed: int) -> np.ndarray:
    """Index array of shape (samples, n): each row draws n sheets with replacement."""
    return np.random.default_rng(seed).integers(0, n, (samples, n))


def estimate(measure: Callable[[np.ndarray], np.ndarray], draws: np.ndarray, level: float) -> Estimate:
    """A measure over the sheets, with a percentile interval over the draws.

    Args:
        measure: Takes an index array of shape (k, n) and returns k values, one per row.
        draws: Index array from draw_sheets.
        level: Coverage of the interval, such as 0.95.

    Returns:
        The measure with every sheet once, and its interval.
    """
    tail = 50 * (1 - level)
    low, high = np.percentile(measure(draws), [tail, 100 - tail])
    return Estimate(value=float(measure(np.arange(draws.shape[1])[None])[0]), low=float(low), high=float(high))


def f1_from_counts(detections: np.ndarray, references: np.ndarray, matched: np.ndarray) -> np.ndarray:
    """F1 as 2 * matched / (detections + references); 0 where both are 0."""
    total = np.asarray(detections, float) + references
    return np.divide(2 * np.asarray(matched, float), total, out=np.zeros(total.shape), where=total > 0)


def recall_factor(small: tuple[int, int], large: tuple[int, int], share_1940: float, share_later: float) -> float:
    """Recall in a later period relative to the 1940s, from the change in the share of small waters.

    Recall within each size group stays as in the 1940s.

    Args:
        small: Matched points and points of the 1940s paired with a water surface below the size limit.
        large: The same for larger surfaces.
        share_1940: The report's share of waters below the limit in the 1940s.
        share_later: The report's share of waters below the limit in the later period.

    Returns:
        The factor; 1 when the share does not change.
    """
    recall_small, recall_large = small[0] / small[1], large[0] / large[1]
    later = share_later * recall_small + (1 - share_later) * recall_large
    return later / (share_1940 * recall_small + (1 - share_1940) * recall_large)


def expected_counts(
    detections: np.ndarray, references: np.ndarray, matched: np.ndarray, later_references: np.ndarray, factor: float
) -> tuple[np.ndarray, np.ndarray]:
    """Matches and detections to expect in a later photograph if the model works as in the 1940s.

    Each sheet keeps its number of unmatched detections and its recall, times the factor.

    Args:
        detections: The model's 1940s detections per sheet.
        references: 1940s report points per sheet.
        matched: Matched points per sheet in the 1940s.
        later_references: Report points per sheet in the later period.
        factor: Recall relative to the 1940s, from recall_factor.

    Returns:
        Expected matches and expected detections, per sheet.
    """
    hits = matched / references * factor * later_references
    return hits, hits + detections - matched


def auc_terms(scores: np.ndarray, surviving: np.ndarray, strata: np.ndarray) -> tuple[float, float]:
    """One sheet's part of the stratified AUC, as (weighted sum, weight).

    Within a stratum with s surviving and v vanished points, the AUC is the share of the s * v
    pairs in which the surviving point has the higher score, a tie counting one half. Its
    weight is s * v / (s + v). A stratum with only one of the two groups has no weight.

    Args:
        scores: Score per point.
        surviving: Boolean per point.
        strata: Stratum name per point.

    Returns:
        The sum of weight times AUC over the strata, and the sum of the weights.
    """
    total = weight = 0.0
    for name in np.unique(strata):
        inside = strata == name
        a, b = scores[inside & surviving], scores[inside & ~surviving]
        if len(a) and len(b):
            w = len(a) * len(b) / (len(a) + len(b))
            wins = (a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean()
            total, weight = total + w * float(wins), weight + w
    return total, weight


def pooled_ratio(terms: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """A measure that divides the drawn sheets' summed first column of terms by their summed second column."""
    return lambda draws: terms[draws, 0].sum(1) / terms[draws, 1].sum(1)


def highest_within(heat: np.ndarray, points: np.ndarray, radius_px: float) -> np.ndarray:
    """The highest heatmap value within a radius of each (row, col) point; NaN where no pixel is that near."""
    return -lowest_within(-heat.astype(np.float32), np.ones(heat.shape, bool), points, radius_px)


def scale_to_1940(later: SheetData, photo_1940: SheetData) -> np.ndarray:
    """The later photograph with the mean and standard deviation of the 1940s photograph.

    Both are taken inside the sheet's own mask. The baseline has limits in grey levels that were set
    on a 1940s photograph.

    Args:
        later: The sheet with the later photograph.
        photo_1940: The sheet with the 1940s photograph.

    Returns:
        uint8 grey levels between 1 and 255, and 0 where the later photograph has no data.
    """
    old, new = photo_1940.image[photo_1940.mask].astype(np.float64), later.image[later.mask].astype(np.float64)
    scaled = (later.image - new.mean()) / new.std() * old.std() + old.mean()
    return np.where(later.image > 0, np.clip(np.rint(scaled), 1, 255), 0).astype(np.uint8)


def paired_area(points: np.ndarray, centroids: np.ndarray, areas: np.ndarray, radius_m: float) -> np.ndarray:
    """Area of the water surface paired with each point, NaN for a point without one.

    A point and a surface's centroid are paired when they are each other's nearest within the radius.
    """
    out = np.full(len(points), np.nan)
    i, j = mutual_pairs(points, centroids, radius_m)
    out[i] = areas[j]
    return out


def reading_question_1(over_baseline: Estimate, over_adjusted: Estimate, over_unadjusted: Estimate) -> str:
    """The protocol's reading of macro F1 in the 2000s photographs.

    Args:
        over_baseline: Macro F1 of model 2 minus the baseline's.
        over_adjusted: Macro F1 minus the expected value adjusted for larger waters.
        over_unadjusted: Macro F1 minus the expected value with each sheet's 1940s recall.

    Returns:
        One of the four readings in the table of docs/later_photos_protocol.md.
    """
    if over_baseline.low <= 0:
        return "not shown to find the report's waters better than a simple search for dark spots"
    if over_adjusted.high < 0:
        return "finds some of the waters, less well than in the 1940s photographs"
    if over_unadjusted.low > 0:
        return "finds them better than in the 1940s photographs, measured against this reference"
    return "neither a loss nor a gain is shown"


def reading_question_2(later_auc: Estimate, over_1940: Estimate) -> str:
    """The protocol's reading of the AUC in the 2000s photographs: both intervals must clear their limit."""
    shown = later_auc.low > 0.5 and over_1940.low > 0
    return "tells remaining waters from vanished ones" if shown else "not shown to tell remaining waters from vanished ones"
