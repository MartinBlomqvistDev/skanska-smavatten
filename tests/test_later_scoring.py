import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest
from affine import Affine

from skanska_smavatten.later_scoring import (
    Estimate,
    auc_terms,
    draw_sheets,
    estimate,
    expected_counts,
    f1_from_counts,
    highest_within,
    paired_area,
    pooled_ratio,
    reading_question_1,
    reading_question_2,
    recall_factor,
    scale_to_1940,
)
from skanska_smavatten.sheets import SheetData


def _est(low: float, high: float) -> Estimate:
    return Estimate(value=(low + high) / 2, low=low, high=high)


def test_f1_from_counts_handles_an_empty_sheet() -> None:
    f1 = f1_from_counts(np.array([10, 0, 4]), np.array([20, 0, 6]), np.array([6, 0, 0]))
    assert f1 == pytest.approx([12 / 30, 0, 0])


def test_estimate_draws_whole_sheets_with_a_fixed_seed() -> None:
    values = np.array([0.1, 0.2, 0.6, 0.9])
    draws = draw_sheets(4, 4000, 7)
    assert draws.shape == (4000, 4) and np.array_equal(draws, draw_sheets(4, 4000, 7))
    e = estimate(lambda i: values[i].mean(1), draws, 0.95)
    assert e.value == pytest.approx(0.45)
    assert (e.low, e.high) == pytest.approx(tuple(np.percentile(values[draws].mean(1), [2.5, 97.5])))


def test_recall_factor_follows_the_share_of_small_waters() -> None:
    assert recall_factor((8, 10), (2, 10), 0.9, 0.9) == pytest.approx(1.0)
    assert recall_factor((8, 10), (2, 10), 1.0, 0.5) == pytest.approx((0.5 * 0.8 + 0.5 * 0.2) / 0.8)
    # The figures in docs/later_photos_protocol.md.
    assert recall_factor((100, 151), (31, 180), 2180 / 2529, 933 / 1402) == pytest.approx(0.838, abs=5e-4)
    assert recall_factor((100, 151), (31, 180), 2180 / 2529, 826 / 1143) == pytest.approx(0.885, abs=5e-4)


def test_expected_counts_keep_recall_and_unmatched_detections() -> None:
    hits, found = expected_counts(np.array([30.0]), np.array([50.0]), np.array([20.0]), np.array([10.0]), 1.0)
    assert (hits[0], found[0]) == (4.0, 14.0)  # recall 0.4 of 10 points, and 10 unmatched detections
    hits, _ = expected_counts(np.array([30.0]), np.array([50.0]), np.array([20.0]), np.array([10.0]), 0.5)
    assert hits[0] == 2.0


def test_auc_terms_compare_only_within_a_stratum() -> None:
    # Woodland points all score 0 and mostly vanish: across strata that looks like skill, within them it is none.
    scores = np.array([0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0])
    surviving = np.array([True, True, False, True, False, False, False])
    strata = np.array(["open"] * 3 + ["woodland"] * 4)
    total, weight = auc_terms(scores, surviving, strata)
    assert weight == pytest.approx(2 * 1 / 3 + 1 * 3 / 4)
    assert total / weight == pytest.approx(0.5)
    total, weight = auc_terms(scores, surviving, np.full(7, "all"))
    assert total / weight > 0.6


def test_auc_terms_count_wins_and_ties_and_skip_a_one_sided_stratum() -> None:
    total, weight = auc_terms(np.array([0.9, 0.2, 0.2, 0.1]), np.array([True, True, False, False]), np.full(4, "open"))
    assert total / weight == pytest.approx((1 + 1 + 0.5 + 1) / 4)
    assert auc_terms(np.array([0.9, 0.2]), np.array([True, True]), np.full(2, "open")) == (0.0, 0.0)
    ratio = pooled_ratio(np.array([[1.0, 2.0], [3.0, 3.0]]))
    assert ratio(np.array([[0, 1], [0, 0]])) == pytest.approx([0.8, 0.5])


def test_highest_within_takes_the_peak_inside_the_radius_only() -> None:
    heat = np.zeros((60, 60), np.float16)
    heat[30, 54] = 0.75  # 24 px away
    heat[30, 57] = 1.0  # 27 px away
    assert highest_within(heat, np.array([[30.0, 30.0]]), 25) == pytest.approx([0.75])


def test_scale_to_1940_matches_mean_and_spread_inside_the_masks() -> None:
    rng = np.random.default_rng(5)
    mask = np.ones((80, 80), bool)
    mask[:10] = False
    old = rng.normal(170, 20, mask.shape).clip(1, 255).astype(np.uint8)
    new = rng.normal(80, 30, mask.shape).clip(1, 255).astype(np.uint8)
    new[:, 0] = 0  # no photograph
    grid = Affine(1, 0, 0, 0, -1, 0)
    a = SheetData("2D9h", old, mask, grid, np.zeros((0, 2)), (0, 0), False)
    b = SheetData("2D9h", new, mask & (new > 0), grid, np.zeros((0, 2)), (0, 0), False)
    out = scale_to_1940(b, a)
    assert (out[:, 0] == 0).all() and (out[:, 1:] > 0).all()
    assert out[b.mask].mean() == pytest.approx(old[mask].mean(), abs=1)
    assert out[b.mask].std() == pytest.approx(old[mask].std(), abs=1)
    assert np.array_equal(scale_to_1940(a, a), old)


def test_paired_area_gives_nan_without_a_surface() -> None:
    area = paired_area(np.array([[0.0, 0.0], [400.0, 0.0]]), np.array([[10.0, 0.0]]), np.array([700.0]), 50)
    assert area[0] == 700 and np.isnan(area[1])


def test_reading_question_1_has_the_protocols_four_outcomes() -> None:
    above, below, around = _est(0.01, 0.1), _est(-0.1, -0.01), _est(-0.05, 0.05)
    assert reading_question_1(around, above, above).startswith("not shown")
    assert "less well" in reading_question_1(above, below, below)
    assert "better than" in reading_question_1(above, above, above)
    assert reading_question_1(above, above, around).startswith("neither")
    assert reading_question_1(above, around, below).startswith("neither")


def test_reading_question_2_needs_both_intervals() -> None:
    assert reading_question_2(_est(0.52, 0.7), _est(0.01, 0.2)).startswith("tells")
    assert reading_question_2(_est(0.48, 0.7), _est(0.01, 0.2)).startswith("not shown")
    assert reading_question_2(_est(0.52, 0.7), _est(-0.01, 0.2)).startswith("not shown")


def _step():
    path = Path(__file__).parents[1] / "pipeline" / "21_later_test.py"
    spec = importlib.util.spec_from_file_location("later_test_step", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_is_current_refuses_an_output_older_than_its_photograph(tmp_path: Path) -> None:
    step = _step()
    photo, out = tmp_path / "photo.npz", tmp_path / "heat.npz"
    photo.write_bytes(b"")
    assert not step.is_current(out, photo)
    out.write_bytes(b"")
    os.utime(photo, (1000, 1000))
    assert step.is_current(out, photo)
    os.utime(out, (900, 900))
    with pytest.raises(SystemExit, match="is older than"):
        step.is_current(out, photo)


def test_weights_never_predict_a_sheet_they_were_trained_on(tmp_path: Path) -> None:
    step = _step()
    cfg = {"variant": "A", "seed": 1, "device": "cpu"}
    model_cfg = {"seed": 1, "epochs": 30, "base_width": 4, "split": {"development_folds": [["2C2i"], ["2D0f"]]}}
    weights = step.Weights(cfg, model_cfg, tmp_path)
    assert weights.run_dir("2D0f", 1) == tmp_path / "A" / "fold2"
    assert weights.run_dir("2C1e", 1) == tmp_path / "A" / "final"
    assert weights.run_dir("2C2i", 2) == tmp_path / "seeds" / "2" / "A" / "fold1"
    with pytest.raises(SystemExit, match="no finished model"):
        weights.check("2D0f", 1)

    def write(trained_on: list[str], epochs: int = 30) -> None:
        run_dir = tmp_path / "A" / "fold2"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "model.pt").write_bytes(b"")
        run = {"variant": "A", "seed": 1, "epochs": epochs, "bands": ["photo"], "smoke_test": False}
        (run_dir / "run.json").write_text(step.json.dumps(run | {"train_sheets": trained_on}))

    write(["2C2i"])
    weights.check("2D0f", 1)
    write(["2C2i", "2D0f"])
    with pytest.raises(SystemExit, match="trained on 2D0f"):
        weights.check("2D0f", 1)
    write(["2C2i"], epochs=2)
    with pytest.raises(SystemExit, match="does not follow"):
        weights.check("2D0f", 1)
