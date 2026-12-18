"""Scoring of the test sheets of protocol 2 (docs/model_protocol_v2.md, section Test).

Model 2, model 1 and the baseline are matched to the report points in the same way as in the
cross-validation, with crossval.match_counts. Each sheet's result adds its 1940s count in table
A.3. Each method's summary holds the macro-averaged F1, the primary metric, beside the pooled
figures.
"""

import csv
import json
from pathlib import Path

import numpy as np
from pydantic import Field, computed_field

from skanska_smavatten.baseline import BaselineConfig
from skanska_smavatten.crossval import MatchCounts, inside_mask, pooled_counts
from skanska_smavatten.sheets import SheetData, world_to_pixels


class SheetResult(MatchCounts):
    """One method's counts and scores on one sheet, beside the sheet's count in table A.3.

    Attributes:
        sheet: Economic map sheet code.
        report_count: The sheet's 1940s count in table A.3.
    """

    sheet: str
    report_count: int = Field(gt=0)

    @computed_field
    @property
    def count_error_pct(self) -> float:
        """Detections against the count in table A.3, in per cent of that count."""
        return 100 * (self.detections - self.report_count) / self.report_count


class MethodSummary(MatchCounts):
    """One method over several sheets.

    The counts are summed over the sheets, so precision, recall, f1, recall_surviving and
    recall_vanished are micro-averaged (pooled).

    Attributes:
        sheets: Number of sheets.
        macro_f1: Mean of the sheets' F1, each sheet weighing the same; the primary metric.
        report_count: Sum of the sheets' counts in table A.3.
    """

    sheets: int
    macro_f1: float
    report_count: int = Field(gt=0)

    @computed_field
    @property
    def count_error_pct(self) -> float:
        """All detections against the summed count in table A.3, in per cent of that count."""
        return 100 * (self.detections - self.report_count) / self.report_count


def summarise_method(results: list[SheetResult]) -> MethodSummary:
    """Macro-averaged F1 and pooled counts of one method over its sheets.

    Args:
        results: One result per sheet.

    Returns:
        The summary over the sheets.

    Raises:
        ValueError: If the list is empty or holds a sheet twice.
    """
    if not results:
        raise ValueError("no sheet results to summarise")
    if len({r.sheet for r in results}) != len(results):
        raise ValueError("a sheet is scored twice")
    return MethodSummary(
        sheets=len(results),
        macro_f1=float(np.mean([r.f1 for r in results])),
        report_count=sum(r.report_count for r in results),
        **pooled_counts(results),
    )


def report_counts(table_csv: Path, epoch: str = "1940") -> dict[str, int]:
    """The count per sheet in table A.3 for one epoch.

    Args:
        table_csv: Table A.3 as CSV with the columns sheet, epoch, count and area_m2.
        epoch: '1940', '1980' or '2000'.

    Returns:
        Count per sheet code.
    """
    with table_csv.open(encoding="utf-8") as fh:
        return {r["sheet"]: int(r["count"]) for r in csv.DictReader(fh) if r["epoch"] == epoch}


def selected_model2(crossval: dict) -> tuple[str, float]:
    """The variant and threshold that the cross-validation selected for model 2.

    B when the selection rule was applied and selected it. Otherwise A, which must then have
    finished its cross-validation. The threshold is the one chosen for that variant.

    Args:
        crossval: crossval.json as pipeline/09_cross_validate.py writes it.

    Returns:
        The variant and its chosen threshold.

    Raises:
        ValueError: If the selection was not applied and variant A is not complete.
    """
    selection = crossval["selection"]
    if selection["status"] == "applied":
        variant = "B" if selection["b_selected"] else "A"
    elif crossval["variants"].get("A", {}).get("status") == "complete":
        variant = "A"
    else:
        raise ValueError("the selection rule was not applied and variant A is not complete")
    return variant, float(crossval["variants"][variant]["chosen_threshold"])


def baseline_detections(candidates_dir: Path, sheet: str, config: BaselineConfig) -> np.ndarray:
    """The accepted baseline candidates of one sheet, written by pipeline/03_baseline.py.

    Args:
        candidates_dir: Directory holding <sheet>/summary.json and <sheet>/candidates.csv.
        sheet: Economic map sheet code.
        config: The baseline parameters the candidates must have been found with.

    Returns:
        (n, 2) array of easting, northing in SWEREF 99 TM.

    Raises:
        ValueError: If the candidates were found with other parameters, or summary.json and
            candidates.csv disagree on how many were accepted.
    """
    summary = json.loads((candidates_dir / sheet / "summary.json").read_text(encoding="utf-8"))
    if BaselineConfig(**summary["config"]) != config:
        raise ValueError(f"the baseline candidates of {sheet} were found with other parameters than the configuration")
    with (candidates_dir / sheet / "candidates.csv").open(encoding="utf-8") as fh:
        accepted = [(float(r["easting"]), float(r["northing"])) for r in csv.DictReader(fh) if r["accepted"] == "True"]
    if len(accepted) != summary["accepted"]:
        raise ValueError(
            f"{sheet}: summary.json counts {summary['accepted']} accepted candidates, candidates.csv {len(accepted)}"
        )
    return np.array(accepted, dtype=float).reshape(-1, 2)


def detections_on_sheet(world: np.ndarray, data: SheetData) -> np.ndarray:
    """Positions in SWEREF 99 TM as (row, col) pixels of a prepared sheet, keeping those inside its mask.

    The heatmap peaks are taken inside the mask, so the baseline's detections are held to it too.

    Args:
        world: (n, 2) array of easting, northing.
        data: The prepared sheet.

    Returns:
        (k, 2) array of (row, col), k <= n.
    """
    pixels = world_to_pixels(world, data.transform)
    return pixels[inside_mask(pixels, data.mask)]
