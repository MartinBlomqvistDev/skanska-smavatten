"""Out-of-fold scoring of protocol 2 (docs/model_protocol_v2.md).

Matching per sheet, surviving and vanished points, the threshold choice, the rule for selecting
variant B over A, the correlation of F1 with forest share, and the out-of-fold heatmaps of each
variant's finished folds. Also the output folder of a run with another training seed.
"""

import json
import math
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, computed_field, model_validator
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from skanska_smavatten.model import find_peaks, match_pairs, scores
from skanska_smavatten.reference import load_points
from skanska_smavatten.sheets import SheetData, world_to_pixels

ALIGN_TOLERANCE_PX = 1e-3
# Scores computed in different ways can differ in the last bits when they are equal in exact arithmetic.
# Comparisons in the threshold choice and the selection rule allow this much.
TOLERANCE = 1e-9


def surviving_mask(points_1940: np.ndarray, points_2000: np.ndarray, radius_m: float) -> np.ndarray:
    """Which 1940s points have a 2000s point within radius_m.

    Args:
        points_1940: (n, 2) array of easting, northing in metres.
        points_2000: (m, 2) array in the same coordinates.
        radius_m: Largest distance, inclusive, at which a 1940s point counts as surviving.

    Returns:
        Boolean array of length n; all False when there are no 2000s points.
    """
    if len(points_1940) == 0 or len(points_2000) == 0:
        return np.zeros(len(points_1940), dtype=bool)
    distance, _ = cKDTree(points_2000).query(points_1940)
    return distance <= radius_m


def sheet_survival(points_csv: Path, data: SheetData, radius_m: float) -> np.ndarray:
    """Surviving flag of each 1940s reference point of a prepared sheet, in the order of data.points.

    Both epochs are read as printed, without the sheet's offset. In the figure the 2000s points
    lie about 17 m from the 1940s points for the same water. This rule does not correct for that;
    pipeline/18_woodland_survival.py measures it. The 1940s points are checked to map onto
    data.points one by one with the sheet's offset and transform, so that each flag belongs to
    the point at the same index.

    Args:
        points_csv: Reference points CSV written by pipeline/02_extract_reference.py.
        data: The prepared sheet.
        radius_m: Survival radius, survival_radius_m in config/model_v2.yaml.

    Returns:
        Boolean array with one flag per row of data.points.

    Raises:
        ValueError: If the 1940s points in points_csv do not line up with data.points.
    """
    printed = load_points(points_csv, data.sheet, "1940", apply_offset=False)
    pixels = world_to_pixels(printed + np.array(data.offset_m), data.transform)
    if pixels.shape != data.points.shape or not np.allclose(pixels, data.points, rtol=0, atol=ALIGN_TOLERANCE_PX):
        raise ValueError(f"the 1940s points of {data.sheet} in {points_csv} do not line up with its prepared points")
    later = load_points(points_csv, data.sheet, "2000", apply_offset=False)
    return surviving_mask(printed, later, radius_m)


def inside_mask(points: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Which (row, col) points lie inside mask, judged at the rounded pixel clipped to the raster.

    This is the rule by which pipeline/06_train.py and pipeline/07_test.py leave out reference
    points outside the sheet mask.

    Args:
        points: (n, 2) array of (row, col) pixel coordinates.
        mask: 2-D boolean array.

    Returns:
        Boolean array of length n.
    """
    if len(points) == 0:
        return np.zeros(0, dtype=bool)
    idx = np.clip(points.round().astype(int), 0, np.array(mask.shape) - 1)
    return mask[idx[:, 0], idx[:, 1]]


class MatchCounts(BaseModel):
    """Detections, report points and matches, with the report points split into surviving and vanished.

    Attributes:
        detections: Peaks found in the heatmap.
        references: Report points inside the sheet mask.
        matched: Report points matched one to one to a detection.
        surviving: Report points with a 2000s point within the survival radius.
        surviving_matched: Matched report points that are surviving.
        vanished: Report points that are not surviving.
        vanished_matched: Matched report points that are vanished.
    """

    model_config = ConfigDict(frozen=True)

    detections: int
    references: int
    matched: int
    surviving: int
    surviving_matched: int
    vanished: int
    vanished_matched: int

    @model_validator(mode="after")
    def _consistent(self) -> "MatchCounts":
        """Rejects counts that cannot come from one matching."""
        if self.surviving + self.vanished != self.references:
            raise ValueError("surviving and vanished must add up to references")
        if self.surviving_matched + self.vanished_matched != self.matched:
            raise ValueError("surviving_matched and vanished_matched must add up to matched")
        if not 0 <= self.surviving_matched <= self.surviving or not 0 <= self.vanished_matched <= self.vanished:
            raise ValueError("matched points in a group cannot exceed the group")
        if self.matched > self.detections:
            raise ValueError("matched cannot exceed detections")
        return self

    def counts(self) -> dict[str, int]:
        """The seven counts alone, without the scores computed from them or the fields of a subclass."""
        return self.model_dump(include=set(MatchCounts.model_fields))

    @computed_field
    @property
    def precision(self) -> float:
        """Matched over detections; 0.0 without detections."""
        return scores(self.detections, self.references, self.matched)["precision"]

    @computed_field
    @property
    def recall(self) -> float:
        """Matched over report points; 0.0 without report points."""
        return scores(self.detections, self.references, self.matched)["recall"]

    @computed_field
    @property
    def f1(self) -> float:
        """Harmonic mean of precision and recall; 0.0 when both are 0."""
        return scores(self.detections, self.references, self.matched)["f1"]

    @computed_field
    @property
    def recall_surviving(self) -> float | None:
        """Share of surviving report points matched; None without surviving points."""
        return self.surviving_matched / self.surviving if self.surviving else None

    @computed_field
    @property
    def recall_vanished(self) -> float | None:
        """Share of vanished report points matched; None without vanished points."""
        return self.vanished_matched / self.vanished if self.vanished else None


class SheetScore(MatchCounts):
    """Counts and scores of one sheet's out-of-fold heatmap at one threshold.

    Attributes:
        sheet: Economic map sheet code.
        threshold: Peak threshold passed to find_peaks.
    """

    sheet: str
    threshold: float


class ThresholdSummary(MatchCounts):
    """Scores over several sheets at one threshold.

    The counts are summed over the sheets, so precision, recall, f1, recall_surviving and
    recall_vanished are micro-averaged (pooled).

    Attributes:
        threshold: Peak threshold passed to find_peaks.
        sheets: Number of sheets.
        macro_f1: Mean of the sheets' F1, each sheet weighing the same.
    """

    threshold: float
    sheets: int
    macro_f1: float


def peaks_by_threshold(
    heat: np.ndarray, mask: np.ndarray, thresholds: list[float], min_distance_px: int
) -> dict[float, np.ndarray]:
    """The peaks find_peaks returns at each threshold, from one call at the lowest.

    find_peaks orders its peaks from the highest value and drops each peak closer than
    min_distance_px to a higher one it keeps. The peaks above a higher threshold come first in
    that order, and none of them is dropped for a peak below that threshold. So the peaks at a
    higher threshold are the ones at the lowest threshold whose value exceeds it, in the same
    order: the same array find_peaks returns, for one pass over the sheet instead of one per
    threshold. The heatmap is compared in float32, as find_peaks compares it.

    Args:
        heat: 2-D heatmap; float16 is widened to float32.
        mask: Boolean array of the same shape; peaks outside it are dropped.
        thresholds: Peak thresholds.
        min_distance_px: Window side and smallest distance between peaks, in pixels.

    Returns:
        A (k, 3) array of row, col and value per threshold, as find_peaks returns it.
    """
    low = find_peaks(np.asarray(heat, dtype=np.float32), mask, min(thresholds), min_distance_px)
    return {t: low[low[:, 2] > t] for t in thresholds}


def score_sheet(
    heat: np.ndarray,
    data: SheetData,
    surviving: np.ndarray,
    thresholds: list[float],
    match_radius_m: float,
    min_peak_distance_m: float,
) -> list[SheetScore]:
    """Scores one sheet's heatmap against its report points at each threshold.

    Detections are the peaks find_peaks returns, taken through peaks_by_threshold. Report points
    outside the sheet mask are left out, as inside_mask decides. At each threshold, detections
    and report points are matched once, one to one, with match_pairs; the matched report points
    are then counted as surviving or vanished.

    Args:
        heat: Heatmap of the sheet's image shape; float16 is widened to float32.
        data: The prepared sheet, at 1 m per pixel.
        surviving: Surviving flag of each row of data.points, as sheet_survival returns.
        thresholds: Peak thresholds.
        match_radius_m: Largest distance between a matched detection and report point.
        min_peak_distance_m: Smallest distance between two detections.

    Returns:
        The sheet's counts and scores, one per threshold in the order given.

    Raises:
        ValueError: If the heatmap or the flags do not fit the sheet, or its pixels are not 1 m.
    """
    if heat.shape != data.mask.shape:
        raise ValueError(f"heatmap of {data.sheet} has shape {heat.shape}, its mask {data.mask.shape}")
    return [
        SheetScore(sheet=data.sheet, threshold=t, **match_counts(det[:, :2], data, surviving, match_radius_m).counts())
        for t, det in peaks_by_threshold(heat, data.mask, thresholds, int(min_peak_distance_m)).items()
    ]


def match_counts(detections: np.ndarray, data: SheetData, surviving: np.ndarray, match_radius_m: float) -> MatchCounts:
    """Matches detections one to one to a sheet's report points and counts the matches per group.

    Report points outside the sheet mask are left out, as inside_mask decides. Detections and
    report points are matched once with match_pairs; the matched report points are then counted
    as surviving or vanished.

    Args:
        detections: (k, 2) array of (row, col) pixel coordinates.
        data: The prepared sheet, at 1 m per pixel.
        surviving: Surviving flag of each row of data.points, as sheet_survival returns.
        match_radius_m: Largest distance between a matched detection and report point.

    Returns:
        The sheet's counts.

    Raises:
        ValueError: If the flags do not fit the sheet, or its pixels are not 1 m.
    """
    tr = data.transform
    if not (math.isclose(abs(tr.a), 1.0, abs_tol=1e-6) and math.isclose(abs(tr.e), 1.0, abs_tol=1e-6) and tr.b == tr.d == 0):
        raise ValueError(f"{data.sheet} is not on a 1 m grid; distances in metres would not be pixels")
    if len(surviving) != len(data.points):
        raise ValueError(f"{len(surviving)} surviving flags for {len(data.points)} points on {data.sheet}")
    inside = inside_mask(data.points, data.mask)
    refs = data.points[inside]
    survives = surviving[inside]
    _, ref_idx = match_pairs(detections, refs, match_radius_m)
    surviving_matched = int(survives[ref_idx].sum())
    return MatchCounts(
        detections=len(detections),
        references=len(refs),
        matched=len(ref_idx),
        surviving=int(survives.sum()),
        surviving_matched=surviving_matched,
        vanished=int((~survives).sum()),
        vanished_matched=len(ref_idx) - surviving_matched,
    )


def pooled_counts(items: list[MatchCounts]) -> dict[str, int]:
    """The counts of several sheets summed, from which pooled (micro-averaged) scores follow."""
    return {k: sum(getattr(item, k) for item in items) for k in MatchCounts.model_fields}


def summarise(sheet_scores: list[SheetScore]) -> ThresholdSummary:
    """Macro-averaged F1 and pooled counts over sheets scored at one threshold.

    Args:
        sheet_scores: One score per sheet, all at the same threshold.

    Returns:
        The summary over the sheets.

    Raises:
        ValueError: If the list is empty, mixes thresholds or holds a sheet twice.
    """
    if not sheet_scores:
        raise ValueError("no sheet scores to summarise")
    thresholds = {s.threshold for s in sheet_scores}
    if len(thresholds) != 1:
        raise ValueError(f"sheet scores mix thresholds {sorted(thresholds)}")
    if len({s.sheet for s in sheet_scores}) != len(sheet_scores):
        raise ValueError("a sheet is scored twice")
    counts = pooled_counts(sheet_scores)
    return ThresholdSummary(
        threshold=thresholds.pop(),
        sheets=len(sheet_scores),
        macro_f1=float(np.mean([s.f1 for s in sheet_scores])),
        **counts,
    )


def choose_threshold(summaries: list[ThresholdSummary]) -> ThresholdSummary:
    """The summary with the highest macro-averaged F1; on a tie, the one with the lower threshold.

    Macro F1 values within TOLERANCE of the highest count as tied with it.

    Args:
        summaries: One summary per threshold.

    Returns:
        The chosen summary.

    Raises:
        ValueError: If summaries is empty.
    """
    if not summaries:
        raise ValueError("no thresholds to choose from")
    best = max(s.macro_f1 for s in summaries)
    return min((s for s in summaries if s.macro_f1 >= best - TOLERANCE), key=lambda s: s.threshold)


class Condition(BaseModel):
    """One condition of the rule for selecting B over A.

    Attributes:
        name: What is measured.
        rule: 'at least' or 'at most', relating value to limit.
        value: The measured value.
        limit: The limit from select_b_if in config/model_v2.yaml.
        holds: Whether the value meets the limit, within TOLERANCE.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    rule: str
    value: float
    limit: float
    holds: bool


class Selection(BaseModel):
    """The outcome of the rule for selecting B over A, each variant at its own threshold.

    Attributes:
        threshold_a: A's chosen threshold.
        threshold_b: B's chosen threshold.
        sheets: Number of sheets compared.
        conditions: The three conditions, in the protocol's order.
    """

    model_config = ConfigDict(frozen=True)

    threshold_a: float
    threshold_b: float
    sheets: int
    conditions: list[Condition]

    @computed_field
    @property
    def b_selected(self) -> bool:
        """True only if every condition holds."""
        return all(c.holds for c in self.conditions)


def select_b(
    a: list[SheetScore],
    b: list[SheetScore],
    min_macro_f1_gain: float,
    min_sheets_better: int,
    max_vanished_recall_drop: float,
) -> Selection:
    """Applies the protocol's three conditions for selecting B over A.

    1. B's macro-averaged F1 exceeds A's by at least min_macro_f1_gain.
    2. B's F1 is higher than A's on at least min_sheets_better sheets. A sheet where the two
       are within TOLERANCE does not count for B.
    3. B's micro-averaged recall on vanished points is at most max_vanished_recall_drop below
       A's.

    Args:
        a: A's per-sheet scores at A's chosen threshold.
        b: B's per-sheet scores at B's chosen threshold, on the same sheets.
        min_macro_f1_gain: select_b_if.min_macro_f1_gain.
        min_sheets_better: select_b_if.min_sheets_better.
        max_vanished_recall_drop: select_b_if.max_vanished_recall_drop.

    Returns:
        Each condition with its value, and whether B is selected.

    Raises:
        ValueError: If the two lists cover different sheets, or there are no vanished points.
    """
    f1_a = {s.sheet: s.f1 for s in a}
    f1_b = {s.sheet: s.f1 for s in b}
    if set(f1_a) != set(f1_b):
        raise ValueError(f"A and B cover different sheets: {sorted(set(f1_a) ^ set(f1_b))}")
    sum_a, sum_b = summarise(a), summarise(b)
    if sum_a.recall_vanished is None or sum_b.recall_vanished is None:
        raise ValueError("there are no vanished points to compare recall on")
    gain = sum_b.macro_f1 - sum_a.macro_f1
    better = sum(f1_b[code] > f1_a[code] + TOLERANCE for code in f1_a)
    drop = sum_a.recall_vanished - sum_b.recall_vanished
    conditions = [
        Condition(
            name="macro_f1_gain",
            rule="at least",
            value=gain,
            limit=min_macro_f1_gain,
            holds=gain >= min_macro_f1_gain - TOLERANCE,
        ),
        Condition(
            name="sheets_where_b_has_higher_f1",
            rule="at least",
            value=better,
            limit=min_sheets_better,
            holds=better >= min_sheets_better,
        ),
        Condition(
            name="vanished_recall_drop",
            rule="at most",
            value=drop,
            limit=max_vanished_recall_drop,
            holds=drop <= max_vanished_recall_drop + TOLERANCE,
        ),
    ]
    return Selection(threshold_a=sum_a.threshold, threshold_b=sum_b.threshold, sheets=len(f1_a), conditions=conditions)


class Correlation(BaseModel):
    """Spearman rank correlation over sheets.

    Attributes:
        rho: The correlation coefficient; None when either series is constant, which covers fewer
            than two sheets.
        p_value: Two-sided p-value from scipy.stats.spearmanr; None when rho is None.
        sheets: Number of sheets.
    """

    model_config = ConfigDict(frozen=True)

    rho: float | None
    p_value: float | None
    sheets: int


def forest_correlation(f1: dict[str, float], forest_share: dict[str, float]) -> Correlation:
    """Spearman correlation between each sheet's out-of-fold F1 and its forest share.

    Args:
        f1: F1 per sheet code, at the variant's chosen threshold.
        forest_share: Forest share per sheet code; it may hold other sheets too.

    Returns:
        The correlation over the sheets in f1.

    Raises:
        ValueError: If a sheet in f1 has no forest share.
    """
    missing = sorted(set(f1) - set(forest_share))
    if missing:
        raise ValueError(f"no forest share for {missing}")
    codes = sorted(f1)
    x, y = [f1[c] for c in codes], [forest_share[c] for c in codes]
    if len(set(x)) < 2 or len(set(y)) < 2:
        return Correlation(rho=None, p_value=None, sheets=len(codes))
    result = spearmanr(x, y)
    return Correlation(rho=float(result.statistic), p_value=float(result.pvalue), sheets=len(codes))


def seed_run(cfg: dict, seed: int, model_dir: Path) -> tuple[dict, Path]:
    """The configuration and output directory of protocol 2 runs with another training seed.

    Args:
        cfg: The protocol 2 configuration.
        seed: The training seed to use in its place.
        model_dir: The directory of protocol 2's own runs, such as out/model2.

    Returns:
        The configuration with the seed replaced, and model_dir/seeds/<seed>.

    Raises:
        ValueError: If seed is the configuration's own.
    """
    if seed == cfg["seed"]:
        raise ValueError(f"{seed} is the configuration's own seed, trained without --seed")
    return cfg | {"seed": seed}, model_dir / "seeds" / str(seed)


def out_of_fold_heatmaps(variant_dir: Path, cfg: dict) -> tuple[dict[str, Path], list[dict]]:
    """The out-of-fold heatmap of every development sheet, from the finished folds of one variant.

    Args:
        variant_dir: out/model2/<variant>; its name is the variant.
        cfg: The protocol 2 configuration.

    Returns:
        Heatmap path per sheet code, and the run.json of each finished fold. Both are empty when
        no fold has finished.

    Raises:
        SystemExit: If a finished fold is a short test run, belongs to another variant or fold,
            was trained with other epochs, samples_per_epoch or seed than the configuration,
            holds out other sheets than the configuration's fold, or lacks a heatmap; or if the
            finished folds leave a development sheet without a heatmap.
    """
    folds = cfg["split"]["development_folds"]
    heat: dict[str, Path] = {}
    runs = []
    for run_json in sorted(variant_dir.glob("fold*/run.json")):
        run = json.loads(run_json.read_text(encoding="utf-8"))
        fold_dir = run_json.parent
        if run.get("smoke_test"):
            raise SystemExit(f"{fold_dir} is a short test run; those belong under smoke/")
        if run.get("variant") != variant_dir.name:
            raise SystemExit(f"{fold_dir}: run.json says variant {run.get('variant')}, the folder {variant_dir.name}")
        if fold_dir.name != f"fold{run['fold']}":
            raise SystemExit(f"{run_json} says fold {run['fold']}")
        for key in ("epochs", "samples_per_epoch", "seed"):
            if run.get(key) != cfg[key]:
                raise SystemExit(f"{fold_dir}: {key} is {run.get(key)} in run.json and {cfg[key]} in the configuration")
        expected = folds[int(run["fold"]) - 1]
        if sorted(run["held_out_sheets"]) != sorted(expected):
            raise SystemExit(f"{fold_dir} held out {run['held_out_sheets']}; the configuration's fold is {expected}")
        for code in run["held_out_sheets"]:
            path = fold_dir / "heat" / f"{code}.npz"
            if not path.exists():
                raise SystemExit(f"{path} is missing")
            if code in heat:
                raise SystemExit(f"{code} has two out-of-fold heatmaps: {heat[code]} and {path}")
            heat[code] = path
        runs.append(run)
    if runs:
        missing = [code for fold in folds for code in fold if code not in heat]
        if missing:
            done = ", ".join(r["fold"] for r in runs)
            raise SystemExit(f"{variant_dir}: finished folds {done} leave {missing} without an out-of-fold heatmap")
    return heat, runs
