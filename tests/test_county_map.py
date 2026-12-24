from pathlib import Path

import numpy as np
import pytest
import torch
from affine import Affine
from torch import nn

from skanska_smavatten.county_map import MeanOfModels, positions, read_sheets, without_repeats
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
