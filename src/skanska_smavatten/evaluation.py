"""Comparison of detections with the reference of Andersson et al. (2005).

Sheet level: count and area against table A.3. Point level: reference points (figure A.2,
shifted by the frozen offset) matched to detections within a radius. The ceiling is the number
of reference points with any dark candidate within the radius, before the filters.
"""

import csv
import json
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict
from scipy.stats import rankdata

from skanska_smavatten.reference import OFFSET_M, load_points

MATCH_RADIUS_M = 25.0


class Evaluation(BaseModel):
    """Result of comparing one sheet's baseline output with the 2005 reference.

    Distances are in SWEREF 99 TM metres; matching uses MATCH_RADIUS_M.

    Attributes:
        sheet: Economic map sheet code.
        reference_count: Number of small waters on the sheet in table A.3.
        reference_area_m2: Their total area in table A.3, in square metres.
        detected_count: Accepted candidates inside the sheet.
        detected_area_m2: Total area of the accepted candidates, rounded to whole square metres.
        count_error_pct: (detected_count - reference_count) / reference_count in percent,
            rounded to one decimal; None when the reference count is 0.
        area_error_pct: (detected_area_m2 - reference_area_m2) / reference_area_m2 in percent,
            rounded to one decimal; None when the reference area is 0.
        reference_points_found: Reference points, frozen offset applied, with an accepted
            detection within the radius.
        detections_on_reference: Accepted detections with a reference point within the radius.
        ceiling_points_with_any_candidate: Reference points with a candidate of at least the
            configured minimum area within the radius, whatever filters it fails.
        measured_offset_m: Offset (east, north) in metres re-estimated on this sheet by
            measure_offset, rounded to 0.1 m; None when no point found a candidate.
        measured_offset_pairs: Number of point and candidate pairs behind measured_offset_m.
    """

    model_config = ConfigDict(frozen=True)

    sheet: str
    reference_count: int
    reference_area_m2: int
    detected_count: int
    detected_area_m2: int
    count_error_pct: float | None
    area_error_pct: float | None
    reference_points_found: int
    detections_on_reference: int
    ceiling_points_with_any_candidate: int
    measured_offset_m: tuple[float, float] | None
    measured_offset_pairs: int


def nearest_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """For each row of a, the distance to the nearest row of b (inf if b is empty).

    Args:
        a: (n, 2) array of points.
        b: (m, 2) array of points in the same units as a.

    Returns:
        (n,) array of Euclidean distances; empty when a is empty.
    """
    if len(a) == 0:
        return np.zeros(0)
    if len(b) == 0:
        return np.full(len(a), np.inf)
    return np.hypot(*(a[:, None, :] - b[None, :, :]).transpose(2, 0, 1)).min(axis=1)


def percent_error(value: float, reference: float) -> float | None:
    """The error of value against reference in percent, rounded to one decimal; None when reference is 0."""
    return round(100 * (value - reference) / reference, 1) if reference else None


def measure_offset(raw_ref: np.ndarray, cand: np.ndarray) -> tuple[tuple[float, float] | None, int]:
    """Re-estimates the reference offset the way it was fixed on 2D9h.

    Starting from OFFSET_M, each printed point is shifted by the current offset and paired with
    its nearest candidate if that lies within 40 m; the new offset is the median of candidate
    minus printed point over the pairs. This runs five times. evaluate reports the result as a
    check and never applies it; prepare_sheet applies it to sheets given baseline candidates
    when it rests on enough pairs.

    Args:
        raw_ref: (n, 2) array of printed reference points, SWEREF 99 TM easting and northing in
            metres, without offset.
        cand: (m, 2) array of candidate positions, SWEREF 99 TM easting and northing in metres.

    Returns:
        The offset as (east, north) in metres rounded to 0.1 m, or None when no point has a
        candidate within 40 m, and the number of pairs in the last iteration (0 with None).
    """
    if len(cand) == 0:
        return None, 0
    off = np.array(OFFSET_M)
    pairs = np.zeros((0, 2))
    for _ in range(5):
        found = []
        for p in raw_ref:
            dist = np.hypot(*(cand - (p + off)).T)
            k = int(dist.argmin())
            if dist[k] < 40:
                found.append(cand[k] - p)
        if not found:
            return None, 0
        pairs = np.array(found)
        off = np.median(pairs, axis=0)
    return (round(float(off[0]), 1), round(float(off[1]), 1)), len(pairs)


def evaluate(sheet: str, baseline_dir: Path, points_csv: Path, table_csv: Path, epoch: str) -> Evaluation:
    """Compares one sheet's baseline output with table A.3 and the figure A.2 points.

    Args:
        sheet: Economic map sheet code.
        baseline_dir: Directory holding <sheet>/summary.json and <sheet>/candidates.csv as
            written by pipeline/03_baseline.py.
        points_csv: Reference points CSV written by pipeline/02_extract_reference.py.
        table_csv: Table A.3 as CSV with the columns sheet, epoch, count and area_m2.
        epoch: Reference epoch, '1940', '1980' or '2000'.

    Returns:
        The comparison for the sheet.

    Raises:
        KeyError: If table_csv has no row for the sheet and epoch.
    """
    table = {(r["sheet"], r["epoch"]): r for r in csv.DictReader(table_csv.open(encoding="utf-8"))}
    ref_row = table[(sheet, epoch)]
    raw_ref = load_points(points_csv, sheet, epoch, apply_offset=False)
    ref = raw_ref + np.array(OFFSET_M)

    summary = json.loads((baseline_dir / sheet / "summary.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((baseline_dir / sheet / "candidates.csv").open(encoding="utf-8")))
    min_area = summary["config"]["min_area_m2"]
    large = [r for r in rows if float(r["area_m2"]) >= min_area]
    cand = np.array([(float(r["easting"]), float(r["northing"])) for r in large]).reshape(-1, 2)
    det = np.array([(float(r["easting"]), float(r["northing"])) for r in rows if r["accepted"] == "True"]).reshape(-1, 2)

    ref_count, ref_area = int(ref_row["count"]), int(ref_row["area_m2"])
    offset, n_pairs = measure_offset(raw_ref, cand)
    return Evaluation(
        sheet=sheet,
        reference_count=ref_count,
        reference_area_m2=ref_area,
        detected_count=summary["accepted"],
        detected_area_m2=summary["accepted_area_m2"],
        count_error_pct=percent_error(summary["accepted"], ref_count),
        area_error_pct=percent_error(summary["accepted_area_m2"], ref_area),
        reference_points_found=int((nearest_distances(ref, det) < MATCH_RADIUS_M).sum()),
        detections_on_reference=int((nearest_distances(det, ref) < MATCH_RADIUS_M).sum()),
        ceiling_points_with_any_candidate=int((nearest_distances(ref, cand) < MATCH_RADIUS_M).sum()),
        measured_offset_m=offset,
        measured_offset_pairs=n_pairs,
    )


def mann_whitney_auc(positive: np.ndarray, negative: np.ndarray) -> float:
    """Area under the ROC curve from the Mann-Whitney U statistic.

    The probability that a randomly drawn positive scores higher than a randomly drawn negative,
    with ties counted as one half.

    Args:
        positive: Scores of the positive class.
        negative: Scores of the negative class.

    Returns:
        The AUC, from 0 to 1.

    Raises:
        ValueError: If either class is empty.
    """
    positive, negative = np.asarray(positive, dtype=float), np.asarray(negative, dtype=float)
    if len(positive) == 0 or len(negative) == 0:
        raise ValueError("Both classes need at least one score")
    ranks = rankdata(np.concatenate([positive, negative]))  # ties get their average rank
    u = ranks[: len(positive)].sum() - len(positive) * (len(positive) + 1) / 2
    return float(u / (len(positive) * len(negative)))
