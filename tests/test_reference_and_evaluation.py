import csv
from pathlib import Path

import numpy as np
import pytest

from skanska_smavatten.evaluation import measure_offset, nearest_distances
from skanska_smavatten.imagery import tiles_for_sheets
from skanska_smavatten.reference import OFFSET_M, load_points


def _write_points(path: Path) -> Path:
    rows = [
        {"sheet": "2D9h", "epoch": "1940", "easting": 437000.0, "northing": 6195000.0},
        {"sheet": "2D9h", "epoch": "1980", "easting": 438000.0, "northing": 6196000.0},
        {"sheet": "3D4g", "epoch": "1940", "easting": 432000.0, "northing": 6220000.0},
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_load_points_filters_and_applies_offset(tmp_path: Path) -> None:
    path = _write_points(tmp_path / "points.csv")
    raw = load_points(path, "2D9h", "1940", apply_offset=False)
    shifted = load_points(path, "2D9h", "1940")
    assert raw.shape == (1, 2)
    assert shifted - raw == pytest.approx(np.array([OFFSET_M]))


def test_load_points_returns_empty_array_for_unknown_sheet(tmp_path: Path) -> None:
    assert load_points(_write_points(tmp_path / "p.csv"), "9Z9z", "1940").shape == (0, 2)


def test_nearest_distances() -> None:
    a = np.array([[0.0, 0.0], [10.0, 0.0]])
    b = np.array([[0.0, 3.0], [50.0, 0.0]])
    assert nearest_distances(a, b) == pytest.approx([3.0, np.hypot(10, 3)])
    assert np.isinf(nearest_distances(a, np.zeros((0, 2)))).all()


def test_measure_offset_recovers_a_known_shift() -> None:
    rng = np.random.default_rng(1)
    raw = rng.uniform(0, 5000, (40, 2))
    shift = np.array([12.0, -40.0])
    clutter = rng.uniform(0, 5000, (200, 2))
    candidates = np.vstack([raw + shift + rng.normal(0, 2, raw.shape), clutter])
    offset, pairs = measure_offset(raw, candidates)
    assert offset == pytest.approx(tuple(shift), abs=2)
    assert pairs >= 38


def test_tiles_for_sheets_picks_intersecting_tiles() -> None:
    def tile(name: str, x0: float, y0: float) -> dict:
        ring = [[x0, y0], [x0 + 10_000, y0], [x0 + 10_000, y0 + 10_000], [x0, y0 + 10_000], [x0, y0]]
        return {"properties": {"name": name}, "geometry": {"coordinates": [ring]}}

    grid = {"features": [tile("619_43", 430_000, 6_190_000), tile("619_45", 450_000, 6_190_000)]}
    assert tiles_for_sheets(grid, ["2D9h"]) == ["619_43"]
