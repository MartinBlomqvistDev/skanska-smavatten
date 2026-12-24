import sqlite3
import struct
from pathlib import Path

import numpy as np
import pytest
import shapely
import torch
from affine import Affine
from torch import nn

from skanska_smavatten.county_map import (
    MeanOfModels,
    classes_at,
    compare_with_report,
    near_water,
    positions,
    read_sheets,
    without_repeats,
)
from skanska_smavatten.model import UNet, predict_sheet
from skanska_smavatten.sheets import SheetData

ROOT = Path(__file__).parents[1]


class _Constant(nn.Module):
    def __init__(self, probability: float) -> None:
        super().__init__()
        self.logit = nn.Parameter(torch.logit(torch.tensor(probability)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.logit.expand(x.shape[0], 1, *x.shape[2:])


def test_mean_of_models_averages_probabilities_and_not_logits() -> None:
    logits = MeanOfModels([_Constant(0.1), _Constant(0.9), _Constant(0.8)])(torch.zeros(1, 1, 4, 4))
    assert torch.sigmoid(logits).detach().numpy() == pytest.approx(np.full((1, 1, 4, 4), 0.6))


def test_one_pass_gives_the_mean_of_the_separate_heatmaps() -> None:
    torch.manual_seed(1)
    networks = [UNet(4), UNet(4)]
    image = np.random.default_rng(1).integers(1, 255, (300, 280), dtype=np.uint8)
    data = SheetData("x", image, image > 0, Affine.identity(), np.zeros((0, 2)), (0.0, 0.0), False)
    separate = np.mean([predict_sheet(network, data) for network in networks], axis=0)
    assert predict_sheet(MeanOfModels(networks), data) == pytest.approx(separate, abs=1e-5)


def test_positions_are_pixel_centres() -> None:
    transform = Affine(1.0, 0.0, 400000.0, 0.0, -1.0, 6200000.0)
    assert positions(np.array([[0, 0, 0.5], [10, 3, 0.4]]), transform).tolist() == [
        [400000.5, 6199999.5],
        [400003.5, 6199989.5],
    ]
    assert positions(np.zeros((0, 3)), transform).shape == (0, 2)


def test_without_repeats_keeps_the_higher_score() -> None:
    places = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [100.0, 0.0]])
    assert without_repeats(places, np.array([0.5, 0.6, 0.4, 0.3]), 15).tolist() == [False, True, False, True]
    assert without_repeats(places[[0, 3]], np.array([0.5, 0.5]), 100).tolist() == [True, True]
    assert without_repeats(places[:0], np.zeros(0), 15).tolist() == []


def test_the_sheets_cover_skane() -> None:
    sheets = read_sheets(ROOT / "config" / "skane_sheets.csv")
    assert len(sheets) == 536
    assert sum(sheets.values()) == pytest.approx(11350, abs=5)
    assert max(sheets.values()) <= 25.0
    assert {"1D8h", "1D9g", "2C0h", "2C1e", "2D0f"} <= set(sheets)


@pytest.fixture
def mark_layer(tmp_path: Path) -> Path:
    """A field with a lake in its north-east corner, and the sea to the west."""
    features = [
        (shapely.box(100, 0, 200, 100) - shapely.box(190, 90, 200, 100), "Åker", 2642),
        (shapely.box(190, 90, 200, 100), "Sjö", 2632),
        (shapely.box(0, 0, 100, 100), "Hav", 2631),
    ]
    path = tmp_path / "mark.gpkg"
    with sqlite3.connect(path) as con:
        con.execute("CREATE TABLE mark (fid INTEGER PRIMARY KEY, geom BLOB, objekttypnr INTEGER, objekttyp TEXT)")
        con.execute("CREATE VIRTUAL TABLE rtree_mark_geom USING rtree(id, minx, maxx, miny, maxy)")
        for fid, (geometry, kind, number) in enumerate(features, start=1):
            blob = b"GP" + bytes([0, 1]) + struct.pack("<i", 3006) + shapely.to_wkb(geometry)
            con.execute("INSERT INTO mark VALUES (?, ?, ?, ?)", (fid, blob, number, kind))
            west, south, east, north = shapely.bounds(geometry)
            con.execute("INSERT INTO rtree_mark_geom VALUES (?, ?, ?, ?, ?)", (fid, west, east, south, north))
    return path


def test_classes_at_reads_the_polygon_and_not_its_box(mark_layer: Path) -> None:
    places = np.array([[150.0, 50.0], [195.0, 95.0], [50.0, 50.0], [500.0, 50.0]])
    assert classes_at(places, mark_layer) == ["Åker", "Sjö", "Hav", None]


def test_near_water_measures_the_distance_to_the_water(mark_layer: Path) -> None:
    places = np.array([[160.0, 95.0], [145.0, 95.0], [195.0, 95.0], [165.0, 65.0]])
    assert near_water(places, mark_layer, 40).tolist() == [True, False, True, True]
    assert near_water(places, mark_layer, 30).tolist() == [True, False, True, False]


def test_compare_with_report_separates_gone_remaining_and_unknown() -> None:
    places = np.array([[0.0, 0.0], [1000.0, 0.0], [2000.0, 0.0], [3000.0, 0.0], [4000.0, 0.0]])
    earlier = np.array([[10.0, 0.0], [1010.0, 0.0], [4010.0, 0.0], [9000.0, 0.0]])
    later = np.array([[1040.0, 0.0], [2060.0, 0.0]])
    on_map = np.array([False, False, False, False, True])
    counts = compare_with_report(places, on_map, earlier, later, match_m=25, remains_m=50)
    assert counts == {
        "places": 5,
        "report_1940s": 4,
        "confirmed": 3,
        "not_on_todays_map": 4,
        "not_on_todays_map_remains": 1,
        "not_on_todays_map_confirmed_and_gone": 1,
        "not_on_todays_map_no_point": 2,
    }


def test_compare_with_report_takes_a_sheet_without_places_or_points() -> None:
    none = np.zeros((0, 2))
    assert set(compare_with_report(none, np.zeros(0, dtype=bool), none, none, 25, 50).values()) == {0}
    assert compare_with_report(np.zeros((1, 2)), np.array([False]), none, none, 25, 50)["not_on_todays_map_no_point"] == 1
