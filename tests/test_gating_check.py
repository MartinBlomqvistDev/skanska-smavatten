import csv
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from affine import Affine

from skanska_smavatten.evaluation import mann_whitney_auc
from skanska_smavatten.relief import ReliefData, lowest_within, save_relief
from skanska_smavatten.sheets import SheetData, save_sheet, world_to_pixels


def test_mann_whitney_auc_on_known_inputs() -> None:
    assert mann_whitney_auc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert mann_whitney_auc(np.array([1.0, 2.0]), np.array([3.0, 4.0])) == 0.0
    assert mann_whitney_auc(np.array([5.0, 5.0]), np.array([5.0])) == 0.5
    # Pairs: 3>2, 3>1, 2=2 (one half), 2>1, so 3.5 of 4.
    assert mann_whitney_auc(np.array([3.0, 2.0]), np.array([2.0, 1.0])) == pytest.approx(0.875)
    with pytest.raises(ValueError):
        mann_whitney_auc(np.array([]), np.array([1.0]))


def test_mann_whitney_auc_matches_counting_pairs_with_many_ties() -> None:
    rng = np.random.default_rng(5)
    pos, neg = rng.integers(0, 4, 40).astype(float), rng.integers(0, 3, 30).astype(float)
    pairs = [1.0 if p > n else 0.5 if p == n else 0.0 for p, n in itertools.product(pos, neg)]
    assert mann_whitney_auc(pos, neg) == pytest.approx(np.mean(pairs))


def test_lowest_within_takes_the_lowest_valid_pixel_inside_the_radius() -> None:
    band = np.zeros((40, 40))
    valid = np.ones(band.shape, bool)
    band[10, 25] = -3.0  # 15 px east of (10, 10): on the radius, counted
    band[10, 26] = -9.0  # 16 px east: outside
    band[12, 12] = -5.0
    valid[12, 12] = False  # lower, but invalid
    band[30, 30] = -1.0  # 0.57 px from (29.6, 30.4)
    valid[0:3, 37:40] = False
    points = np.array([[10.0, 10.0], [29.6, 30.4], [0.0, 0.0], [1.0, 38.6]])
    low = lowest_within(band, valid, points, 15)
    assert low[:3].tolist() == [-3.0, -1.0, 0.0]
    assert np.isnan(lowest_within(band, valid, points[3:], 1)).all()  # no valid pixel within 1 px


SHAPE = (300, 300)
GRID = Affine(1, 0, 1000.25, 0, -1, 1300.75)
OFFSET = (15.0, -44.0)
# Twelve printed 1940s points per sheet, at least 60 m apart; the first four survive.
PRINTED = np.array([(1030.7 + c, 1300.0 - r) for r in (40, 100, 160, 220) for c in (40, 130, 220)])
POINTS_PX = world_to_pixels(PRINTED + np.array(OFFSET), GRID)


def _write_inputs(tmp_path: Path, pits: bool, shuffle: bool = False) -> list[str]:
    """Two development sheets with prepared data, relief bands, a points CSV and a configuration."""
    rows = []
    for code in ("a1", "a2"):
        rows += [{"sheet": code, "epoch": "1940", "easting": e, "northing": n} for e, n in PRINTED]
        rows += [{"sheet": code, "epoch": "2000", "easting": e + 20, "northing": n} for e, n in PRINTED[:4]]
        mask = np.zeros(SHAPE, bool)
        mask[10:-10, 10:-10] = True
        points = POINTS_PX[::-1] if shuffle else POINTS_PX
        sheet = SheetData(code, np.ones(SHAPE, np.uint8), mask, GRID, points, OFFSET, True)
        save_sheet(sheet, tmp_path / "prep" / f"{code}.npz")
        relief = np.zeros(SHAPE, np.float32)
        if pits:
            for r, c in POINTS_PX[4:].round().astype(int):
                relief[r - 1 : r + 2, c - 1 : c + 2] = -2.0
        band = ReliefData(code, relief, np.ones(SHAPE, bool), GRID, 25.0, ("x",))
        save_relief(band, tmp_path / "relief" / f"{code}.npz")
    with (tmp_path / "points.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    config = tmp_path / "model_v2.yaml"
    config.write_text(
        "split:\n  test: [t1]\n  development_folds:\n    - [a1]\n    - [a2]\n"
        "survival_radius_m: 50\ngating_check: {point_window_m: 15, random_seed: 7, min_auc: 0.60}\n",
        encoding="utf-8",
    )
    command = [sys.executable, "pipeline/11_gating_check.py", "--config", str(config)]
    command += ["--prepared", str(tmp_path / "prep"), "--relief", str(tmp_path / "relief")]
    return command + ["--points", str(tmp_path / "points.csv"), "--out", str(tmp_path / "g.json")]


def test_gating_check_end_to_end_passes_when_vanished_points_lie_in_pits(tmp_path: Path) -> None:
    run = subprocess.run(_write_inputs(tmp_path, pits=True), check=True, capture_output=True, text=True)
    result = json.loads((tmp_path / "g.json").read_text(encoding="utf-8"))
    assert f"AUC {result['auc']!r} over 16 vanished" in run.stdout  # printed as written, unrounded
    assert result["sheets"] == ["a1", "a2"]
    assert result["points_1940"] == 24 and result["surviving_share"] == pytest.approx(1 / 3, abs=1e-4)
    assert result["vanished_points"] == result["random_points"] == 16
    assert result["median_lowest_relief_m"] == {"vanished": -2.0, "random": 0.0}
    assert result["auc"] > 0.8 and result["passed"]
    assert result["per_sheet"]["a1"]["vanished"] == 8 and result["per_sheet"]["a1"]["vanished_outside_mask"] == 0


def test_gating_check_fails_on_a_flat_band_and_refuses_reordered_points(tmp_path: Path) -> None:
    subprocess.run(_write_inputs(tmp_path, pits=False), check=True, capture_output=True)
    result = json.loads((tmp_path / "g.json").read_text(encoding="utf-8"))
    assert result["auc"] == 0.5 and not result["passed"]
    run = subprocess.run(_write_inputs(tmp_path, pits=True, shuffle=True), capture_output=True, text=True)
    assert run.returncode != 0 and "do not line up" in run.stderr
