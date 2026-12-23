import json
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import spearmanr

from skanska_smavatten.comparison import (
    PeriodCounts,
    change_from_training_folds,
    common_threshold,
    final_model,
    follows_change,
    log_change,
    model_results,
    neighbours,
    period_runs,
    rank_correlation,
    seed_mean,
    select_c,
    selection_margin,
)
from skanska_smavatten.later_scoring import draw_sheets

RULE = {"min_macro_f1_2000_above": 0.2805, "min_macro_f1_1940": 0.3418}
FOLLOWS = {"auc_2000_above": 0.5, "auc_2000_minus_1940_above": 0.0, "recall_ratio_2000_to_1940": [0.8, 1.25]}


def _counts(matched: list[list[int]]) -> PeriodCounts:
    """Ten detections and ten points on every sheet, so that F1 is matched / 10."""
    m = np.array(matched)
    return PeriodCounts(np.full(m.shape, 10), np.full(len(m), 10), m)


def test_common_threshold_weighs_the_periods_alike() -> None:
    first, later = _counts([[2, 6, 5], [2, 6, 5]]), _counts([[1, 1, 4], [1, 1, 4]])
    assert np.allclose(first.f1()[0], [0.2, 0.6, 0.5])
    assert common_threshold([first]) == 1
    assert common_threshold([first, later]) == 2
    assert common_threshold([_counts([[3, 5, 4]]), _counts([[1, 3, 4]])]) == 1  # a tie goes to the lower threshold


def test_common_threshold_gives_every_sheet_the_same_weight() -> None:
    # pooled over the sheets the second threshold is better, as a mean per sheet the first one
    scores = PeriodCounts(np.array([[10, 10], [100, 100]]), np.array([10, 100]), np.array([[9, 0], [20, 40]]))
    assert scores.matched.sum(axis=0).tolist() == [29, 40]
    assert common_threshold([scores]) == 0


def test_neighbours_stay_within_the_candidates() -> None:
    assert neighbours(0, 3) == [1] and neighbours(1, 3) == [0, 2] and neighbours(2, 3) == [1]


def test_seed_mean_uses_the_same_draws_for_every_seed() -> None:
    draws = draw_sheets(4, 50, 1)
    a, b = np.array([1.0, 2, 3, 4]), np.array([4.0, 3, 2, 1])
    mean = seed_mean([lambda i: a[i].mean(1), lambda i: b[i].mean(1)])
    assert np.allclose(mean(draws), 2.5)


def test_select_c_needs_both_conditions() -> None:
    assert [c.holds for c in select_c(0.2806, 0.3418, RULE)] == [True, True]
    assert [c.holds for c in select_c(0.2805, 0.3417, RULE)] == [False, False]


def test_selection_margin_is_the_larger_of_the_minimum_and_the_seed_spread() -> None:
    assert selection_margin([0.24, 0.27, 0.26], 0.02) == pytest.approx(0.03)
    assert selection_margin([0.24, 0.25], 0.02) == 0.02


@pytest.mark.parametrize(
    ("values", "holds"),
    [
        ((0.6, 0.1, 1.0), [True, True, True, True]),
        ((0.5, 0.0, 0.8), [False, False, True, True]),
        ((0.6, 0.1, 0.79), [True, True, False, True]),
        ((0.6, 0.1, 1.26), [True, True, True, False]),
    ],
)
def test_follows_change_needs_every_condition(values: tuple[float, float, float], holds: list[bool]) -> None:
    assert [c.holds for c in follows_change(*values, FOLLOWS)] == holds


def test_log_change_is_finite_without_waters() -> None:
    assert np.allclose(log_change(np.array([0, 4]), np.array([4, 4])), [np.log(1 / 9), 0])


def test_rank_correlation_agrees_with_scipy_in_every_draw() -> None:
    rng = np.random.default_rng(2)
    x, y = rng.integers(0, 6, 20), rng.integers(0, 6, 20)  # with ties
    draws = draw_sheets(20, 30, 3)
    assert np.allclose(rank_correlation(x, y)(draws), [spearmanr(x[i], y[i]).statistic for i in draws])
    assert rank_correlation(np.ones(20), y)(draws).tolist() == [0.0] * 30


def test_change_from_training_folds_uses_the_other_folds_only() -> None:
    earlier, later, fold = np.array([10, 30, 20]), np.array([10, 15, 5]), np.array([0, 1, 1])
    # sheet 1 gets the change of sheets 2 and 3, 20 / 50; sheets 2 and 3 get that of sheet 1, none
    assert change_from_training_folds(earlier, later, fold) == pytest.approx((10 * 0.4 + 30 + 20) / 60 - 1)


BASE = {"split": {"development_folds": [["1C8h"], ["2D0f"]]}, "epochs": 30, "samples_per_epoch": 2048}


def _write_runs(root: Path, **changes: object) -> None:
    for k, (held_out, train) in enumerate([("1C8h", "2D0f"), ("2D0f", "1C8h")], start=1):
        run = {"model": "C", "fold": k, "seed": 1, "smoke_test": False, "epochs": 30, "samples_per_epoch": 2048}
        run |= {"train_sheets": [train], "held_out_sheets": [held_out]}
        run |= {"train_photographs": {"1940": [train], "2000": [train]}} | changes
        path = root / "C" / "1" / f"fold{k}" / "run.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(run), encoding="utf-8")


def test_period_runs_reads_the_finished_folds(tmp_path: Path) -> None:
    _write_runs(tmp_path)
    assert [run["fold"] for run in period_runs(tmp_path / "C", BASE, 1, ["1940", "2000"])] == [1, 2]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"epochs": 1}, "does not follow the configuration"),
        ({"seed": 2}, "does not follow the configuration"),
        ({"model": "A"}, "does not follow the configuration"),
        ({"smoke_test": True}, "does not follow the configuration"),
        ({"held_out_sheets": ["3D4b"]}, "does not follow the configuration"),
        ({"train_photographs": {"1940": []}}, "does not follow the configuration"),
        ({"train_sheets": ["1C8h", "2D0f"]}, "was trained on"),
        ({"train_photographs": {"1940": [], "2000": ["1C8h"]}}, "was trained on"),
    ],
)
def test_period_runs_refuses_other_runs_and_leaks(tmp_path: Path, changes: dict, message: str) -> None:
    _write_runs(tmp_path, **changes)
    with pytest.raises(SystemExit, match=message):
        period_runs(tmp_path / "C", BASE, 1, ["1940", "2000"])


def test_period_runs_refuses_an_unfinished_fold(tmp_path: Path) -> None:
    _write_runs(tmp_path)
    (tmp_path / "C" / "1" / "fold2" / "run.json").unlink()
    with pytest.raises(SystemExit, match="fold2 is not finished"):
        period_runs(tmp_path / "C", BASE, 1, ["1940", "2000"])


def _row(first: list[list[int]], later: list[list[int]], extra: tuple[int, int], in_1980s: bool) -> dict:
    """One sheet with two thresholds, two seeds and points in the classes open and woodland.

    Args:
        first: Which 1940s points are matched at each threshold; the first point survives.
        later: Which 2000s points are matched at each threshold.
        extra: Unmatched detections in the 1940s and in the 2000s, at both thresholds.
        in_1980s: Whether the sheet has a photograph from the 1980s, here a copy of the 2000s one.
    """
    a, b = np.array(first, bool), np.array(later, bool)
    found = {"1940": (a.sum(1) + extra[0], a), "2000": (b.sum(1) + extra[1], b)}
    found |= {"1980": found["2000"]} if in_1980s else {}
    classes = {period: np.array(["open"] + ["woodland"] * (m.shape[1] - 1)) for period, (_, m) in found.items()}
    terms = {"2000": np.array([3.0, 4.0]), "1940": np.array([1.0, 4.0])}
    return {
        "surviving": np.arange(a.shape[1]) == 0,
        "forest": classes,
        "scored": {("C", seed, period): v for seed in (1, 2) for period, v in found.items()},
        "auc": {("C", seed): terms for seed in (1, 2)},
    }


def test_model_results_pools_and_averages_as_the_protocol_says() -> None:
    rows = [
        _row([[1, 1, 0, 0], [1, 0, 0, 0]], [[1, 0], [0, 0]], (2, 1), True),
        _row([[1, 1], [0, 1]], [[1, 1], [1, 0]], (0, 0), False),
    ]
    # the second seed finds nothing in the 2000s photograph of the first sheet at the first threshold
    rows[0]["scored"]["C", 2, "2000"] = (np.array([1, 1]), np.zeros((2, 2), bool))
    cfg = {"seeds": [1, 2], "threshold_periods": ["1940", "2000"], "bootstrap": {"interval": 0.95}}
    result, f1 = model_results("C", rows, cfg, {"thresholds": [0.2, 0.1]}, draw_sheets(2, 200, 1))

    assert result["thresholds"] == {"1": 0.1, "2": 0.1}
    first, middle, later = (result["periods"][period] for period in ("1940", "1980", "2000"))
    # F1 per sheet: 4 / (4 + 4) and 1 in the 1940s; 2 / (2 + 2) or 0, and 1 in the 2000s
    assert first["macro_f1"] == pytest.approx(0.75) and f1["1940"].tolist() == [0.5, 1]
    assert later["macro_f1_per_seed"] == pytest.approx({"1": 0.75, "2": 0.5}) and f1["2000"].tolist() == [0.25, 1]
    assert (first["references"], middle["references"], later["references"]) == (6, 2, 4) and middle["sheets"] == 1
    # means over the seeds: 1 + 1 or 0 + 1 detections in the 2000s photograph of the first sheet
    assert later["per_sheet"]["detections"] == [1.5, 2] and later["per_sheet"]["matched"] == [0.5, 2]
    assert later["per_sheet"]["references"] == [2, 2] and later["per_sheet"]["f1"] == [0.25, 1]
    assert first["recall"] == pytest.approx(4 / 6) and later["recall"] == pytest.approx((3 / 4 + 2 / 4) / 2)
    assert first["recall_surviving"] == {"points": 2, "recall": 1.0}
    assert first["recall_vanished"] == {"points": 4, "recall": 0.5}
    assert first["recall_by_forest"]["woodland"] == {"points": 4, "recall": 0.5}
    assert first["recall_by_forest"]["edge"] == {"points": 0, "recall": None}

    change = result["change_since_1940s"]
    assert change["auc_2000"]["value"] == pytest.approx(0.75) and change["auc_1940"]["value"] == pytest.approx(0.25)
    assert change["auc_2000_minus_1940"]["value"] == pytest.approx(0.5)
    assert change["recall_ratio_per_seed"] == pytest.approx({"1": (3 / 4) / (4 / 6), "2": (2 / 4) / (4 / 6)})
    # detections fall from 4 + 2 to 2 + 2, or to 1 + 2 with the second seed
    assert change["total_change_per_seed"] == pytest.approx({"1": 4 / 6 - 1, "2": 3 / 6 - 1})
    assert change["total_change"] == pytest.approx((4 / 6 + 3 / 6) / 2 - 1)
    # at 0.2: 3 + 1 to 1 + 1, for both seeds
    assert change["total_change_at_neighbouring_thresholds"] == {"1": {"0.2": -0.5}, "2": {"0.2": -0.5}}
    assert change["log_change_per_sheet"]["1"] == pytest.approx([np.log(2.5 / 4.5), 0])


def _write_final(root: Path, **changes: object) -> Path:
    run = {"variant": "A", "fold": "final", "seed": 1, "smoke_test": False, "epochs": 30, "samples_per_epoch": 2048}
    run |= {"train_sheets": ["1C8h", "2D0f"]} | changes
    root.mkdir(exist_ok=True)
    (root / "run.json").write_text(json.dumps(run), encoding="utf-8")
    return root


def test_final_model_accepts_the_runs_of_both_steps(tmp_path: Path) -> None:
    assert final_model(_write_final(tmp_path / "a"), "A", BASE, 1) == tmp_path / "a" / "model.pt"
    photographs = {"1940": ["1C8h", "2D0f"], "1980": [], "2000": ["2D0f"]}
    c = _write_final(tmp_path / "c", model="C", variant=None, train_photographs=photographs)
    assert final_model(c, "C", BASE, 1) == c / "model.pt"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"fold": "1"}, "does not follow the configuration"),
        ({"seed": 2}, "does not follow the configuration"),
        ({"smoke_test": True}, "does not follow the configuration"),
        ({"variant": "B"}, "does not follow the configuration"),
        ({"train_sheets": ["1C8h"]}, "was not trained on the development sheets"),
        ({"train_sheets": ["1C8h", "2D0f", "1D8h"]}, "was not trained on the development sheets"),
        ({"train_photographs": {"2000": ["1D8h"]}}, "was not trained on the development sheets"),
    ],
)
def test_final_model_refuses_other_runs(tmp_path: Path, changes: dict, message: str) -> None:
    with pytest.raises(SystemExit, match=message):
        final_model(_write_final(tmp_path / "a", **changes), "A", BASE, 1)
