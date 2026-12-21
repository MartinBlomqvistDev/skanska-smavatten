import csv
import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from affine import Affine

from skanska_smavatten.evaluation import evaluate, measure_offset, nearest_distances
from skanska_smavatten.imagery import load_window, tiles_for_sheets
from skanska_smavatten.reference import OFFSET_M, load_points, write_points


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


def test_measure_offset_without_candidates_gives_no_offset() -> None:
    raw = np.array([[0.0, 0.0], [100.0, 0.0]])
    assert measure_offset(raw, np.zeros((0, 2))) == (None, 0)
    assert measure_offset(np.zeros((0, 2)), raw) == (None, 0)


def test_write_points_refuses_an_empty_list_and_keeps_the_file(tmp_path: Path) -> None:
    path = _write_points(tmp_path / "points.csv")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="no reference points"):
        write_points([], path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("accepted", [0, 1])
def test_evaluate_a_sheet_whose_table_count_is_zero(tmp_path: Path, accepted: int) -> None:
    (tmp_path / "2D9h").mkdir()
    summary = {"config": {"min_area_m2": 20}, "accepted": accepted, "accepted_area_m2": 50 * accepted}
    (tmp_path / "2D9h" / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    row = f"{437000 + OFFSET_M[0]},{6195000 + OFFSET_M[1]},50,True\n" * accepted
    (tmp_path / "2D9h" / "candidates.csv").write_text("easting,northing,area_m2,accepted\n" + row, encoding="utf-8")
    table = tmp_path / "table.csv"
    table.write_text("sheet,epoch,count,area_m2\n2D9h,1940,0,0\n", encoding="utf-8")
    result = evaluate("2D9h", tmp_path, _write_points(tmp_path / "points.csv"), table, "1940")
    assert result.count_error_pct is None and result.area_error_pct is None
    assert result.detected_count == accepted and result.reference_count == 0
    assert result.measured_offset_pairs == result.reference_points_found == accepted


def _tile(path: Path, transform: Affine) -> None:
    profile = {"driver": "GTiff", "width": 20, "height": 20, "count": 1, "dtype": "uint8", "crs": "EPSG:3006"}
    with rasterio.open(path, "w", transform=transform, **profile) as dst:
        dst.write(np.full((1, 20, 20), 7, np.uint8))


@pytest.mark.parametrize("grid", [Affine(0.5, 0, 1020, 0, -0.5, 2020), Affine(1, 0, 1020, 0, 1, 2000)])
def test_load_window_needs_tiles_at_one_metre(tmp_path: Path, grid: Affine) -> None:
    _tile(tmp_path / "a.tif", Affine(1, 0, 1000, 0, -1, 2020))
    img, transform = load_window(tmp_path, (1000, 2000, 1020, 2020))
    assert (img == 7).all() and transform.almost_equals(Affine(1, 0, 1000, 0, -1, 2020))
    _tile(tmp_path / "b.tif", grid)
    with pytest.raises(ValueError, match="b.tif is not on a north-up 1 m grid"):
        load_window(tmp_path, (1000, 2000, 1020, 2020))


def test_tiles_for_sheets_picks_intersecting_tiles() -> None:
    def tile(name: str, x0: float, y0: float) -> dict:
        ring = [[x0, y0], [x0 + 10_000, y0], [x0 + 10_000, y0 + 10_000], [x0, y0 + 10_000], [x0, y0]]
        return {"properties": {"name": name}, "geometry": {"coordinates": [ring]}}

    grid = {"features": [tile("619_43", 430_000, 6_190_000), tile("619_45", 450_000, 6_190_000)]}
    assert tiles_for_sheets(grid, ["2D9h"]) == ["619_43"]
