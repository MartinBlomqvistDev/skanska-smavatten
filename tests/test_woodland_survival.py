import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from rasterio.transform import Affine

from skanska_smavatten.sheets import SheetData, save_sheet
from skanska_smavatten.visibility import share_by_class

RULES = {"forest_radius_m": 30, "open_below": 0.10, "woodland_from": 0.75}
OFFSET = (-15.0, 44.0)
TRANSFORM = Affine(1, 0, 400000, 0, -1, 6200400)


def _step18():
    path = Path("pipeline/18_woodland_survival.py")
    spec = importlib.util.spec_from_file_location("woodland_survival", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _printed(points: list[tuple[float, float]]) -> np.ndarray:
    """Points as printed, given east and north of the sheet's corner."""
    return np.array([(400000 + e, 6200000 + n) for e, n in points], dtype=float).reshape(-1, 2)


def _sheet() -> SheetData:
    """A 400 x 400 m sheet whose mask leaves out the 20 m along its eastern edge."""
    mask = np.ones((400, 400), dtype=bool)
    mask[:, 380:] = False
    return SheetData("1X0a", np.ones((400, 400), np.uint8), mask, TRANSFORM, np.empty((0, 2)), OFFSET, False)


def test_share_by_class_counts_each_class_and_all() -> None:
    shares = share_by_class(["open", "open", "woodland"], np.array([True, False, True]))
    assert (shares["open"]["points"], shares["open"]["flagged"], shares["open"]["share"]) == (2, 1, 0.5)
    assert shares["woodland"]["share"] == 1.0 and shares["woodland"]["low"] < 1.0
    assert shares["edge"] == {"points": 0, "flagged": 0, "share": None, "low": None, "high": None}
    assert (shares["all"]["points"], shares["all"]["flagged"]) == (3, 2)
    with pytest.raises(ValueError):
        share_by_class(["open"], np.array([True, False]))
    with pytest.raises(ValueError):
        share_by_class(["forest"], np.array([True]))


def test_sheet_points_classes_and_flags_by_epoch() -> None:
    # forest covers the western half of the grid; the offset moves every point 15 m west and 44 m north
    forest = np.zeros((400, 400), dtype=np.uint8)
    forest[:, :200] = 1
    old = _printed([(80, 150), (300, 150)])  # in the forest, and in the open field
    new = _printed([(110, 150), (300, 300), (398, 150)])  # 30 m from the first, alone in the field, outside the mask
    here = _step18().sheet_points(_sheet(), forest, old, new, RULES, 50)
    classes, surviving = here["1940"]
    assert classes == ["woodland", "open"] and surviving.tolist() == [True, False]
    classes, fresh = here["2000"]
    assert classes == ["woodland", "open"] and fresh.tolist() == [False, True]


def test_sheet_points_measure_survival_inclusively_at_the_radius() -> None:
    old, new, forest = _printed([(100, 100)]), _printed([(150, 100)]), np.zeros((400, 400), dtype=np.uint8)
    assert _step18().sheet_points(_sheet(), forest, old, new, RULES, 50)["1940"][1].tolist() == [True]
    assert _step18().sheet_points(_sheet(), forest, old, new, RULES, 49.9)["1940"][1].tolist() == [False]


def test_displacement_is_the_median_over_mutual_pairs_within_the_radius() -> None:
    old = _printed([(100, 100), (200, 100), (300, 100), (300, 130)])
    # Pairs with the first three; the fourth old point is nearest to the third's pair, which is not its own.
    new = _printed([(106, 84), (207, 85), (305, 82), (100, 390)])
    shift, pairs = _step18().displacement([(old, new), (old[:0], new), (old, new[:0])], 50)
    assert shift.tolist() == [6, -16] and pairs == 3
    assert _step18().displacement([(old, new)], 17.5)[1] == 2


def test_chance_neighbours_count_the_moved_points_only() -> None:
    old = _printed([(200, 200), (200, 900)])
    inside = np.array([True, True])
    # The neighbour at the same place disappears at every shift; one 150 m to the east returns when moved west.
    assert _step18().chance_neighbours(old, old[:1], inside, 50).tolist() == [0, 0]
    east = _step18().chance_neighbours(old, _printed([(350, 200)]), inside, 50)
    assert east.tolist() == [pytest.approx(1 / 24), 0]
    assert _step18().chance_neighbours(old, old[:1], np.array([False, True]), 50).tolist() == [0]


def test_step_reports_the_corrected_and_the_printed_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = _step18()
    # Every water is printed 40 m north of its 1940s point in the 2000s. The last pair is 85 m apart as
    # printed and 45 m apart once the 2000s points are moved back.
    old = [(60, 60), (160, 60), (260, 60), (60, 200)]
    new = [(60, 100), (160, 100), (260, 100), (60, 285)]
    with (tmp_path / "points.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["sheet", "epoch", "easting", "northing"])
        for epoch, points in (("1940", old), ("2000", new)):
            writer.writerows(["1X0a", epoch, 400000 + e, 6200000 + n] for e, n in points)
    protocol = {"survival_radius_m": 50, "split": {"development_folds": [["1X0a"]]}}
    (tmp_path / "model.yaml").write_text(yaml.safe_dump(protocol), encoding="utf-8")
    rules = {**RULES, "protocol_config": str(tmp_path / "model.yaml")}
    (tmp_path / "visibility.yaml").write_text(yaml.safe_dump(rules), encoding="utf-8")
    save_sheet(_sheet(), tmp_path / "1X0a.npz")
    (tmp_path / "mark.gpkg").touch()
    monkeypatch.setattr(module, "forest_polygons", lambda *_: [])
    monkeypatch.setattr(module, "burn", lambda _, data: np.zeros(data.image.shape, np.uint8))
    paths = {"config": "visibility.yaml", "prepared": ".", "points": "points.csv", "gpkg": "mark.gpkg", "out": "out.json"}
    argv = [part for name, value in paths.items() for part in (f"--{name}", str(tmp_path / value))]
    monkeypatch.setattr(sys, "argv", ["18_woodland_survival.py", *argv])
    module.main()
    report = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert report["displacement_m"] == {"east": 0, "north": 40, "pairs": 3}
    assert report["surviving_1940"]["open"]["flagged"] == 4 and report["new_2000"]["all"]["flagged"] == 0
    printed = report["as_printed"]
    assert printed["surviving_1940"]["all"]["flagged"] == 3 and printed["new_2000"]["open"]["flagged"] == 1
    assert report["per_sheet"]["1X0a"]["1940"] == {"open": [4, 4], "edge": [0, 0], "woodland": [0, 0], "all": [4, 4]}
