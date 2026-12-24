"""The map of small waters in the 1940s photographs of all of Skåne.

A place on the map is a peak above a fixed threshold in the mean heatmap of the six final models
of protocol 3. On the sheets the models were trained on, the mean is taken over the six
cross-validation models that had not seen the sheet.
"""

import csv
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from affine import Affine
from scipy.spatial import cKDTree
from torch import nn


class MeanOfModels(nn.Module):
    """Several networks as one, whose probability is the mean of theirs."""

    def __init__(self, networks: Sequence[nn.Module]) -> None:
        super().__init__()
        self.networks = nn.ModuleList(networks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The logits of the mean probability, for model.predict_sheet, which applies the sigmoid."""
        return torch.logit(torch.stack([torch.sigmoid(network(x)) for network in self.networks]).mean(dim=0), eps=1e-6)


def read_sheets(path: Path) -> dict[str, float]:
    """The land area in km2 of every sheet with land in Skåne, from config/skane_sheets.csv."""
    with path.open(encoding="utf-8") as fh:
        return {row["sheet"]: float(row["land_km2"]) for row in csv.DictReader(fh)}


def positions(peaks: np.ndarray, transform: Affine) -> np.ndarray:
    """SWEREF 99 TM easting and northing of the pixel centres of (row, col, score) rows."""
    east, north = transform @ (peaks[:, 1] + 0.5, peaks[:, 0] + 0.5)
    return np.stack([east, north], axis=1).reshape(-1, 2)


def without_repeats(places: np.ndarray, scores: np.ndarray, min_distance: float) -> np.ndarray:
    """Which places to keep so that none lies closer than min_distance to one with a higher score.

    Neighbouring sheets are searched separately, so a water on their common edge can be found twice.

    Args:
        places: (n, 2) easting and northing in metres.
        scores: Heatmap value of each place.
        min_distance: Smallest allowed distance in metres.

    Returns:
        Boolean array of length n.
    """
    keep = np.ones(len(places), dtype=bool)
    if len(places) == 0:
        return keep
    near = cKDTree(places).query_ball_point(places, r=min_distance - 1e-6)
    for i in np.argsort(-scores, kind="stable"):
        if keep[i]:
            keep[[j for j in near[i] if j != i]] = False
    return keep
