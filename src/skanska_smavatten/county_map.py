"""The map of small waters in the 1940s photographs of all of Skåne.

A place on the map is a peak above a fixed threshold in the mean heatmap of the six final models
of protocol 3. On the sheets the models were trained on, the mean is taken over the six
cross-validation models that had not seen the sheet.
"""

import csv
import sqlite3
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import shapely
import torch
from affine import Affine
from scipy.spatial import cKDTree
from torch import nn

from skanska_smavatten.landcover import gpkg_wkb, water_polygons
from skanska_smavatten.model import match_pairs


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


def classes_at(places: np.ndarray, gpkg: Path) -> list[str | None]:
    """Today's land cover class at each place, from Topografi 10's mark layer; None outside Skåne.

    Args:
        places: (n, 2) SWEREF 99 TM easting and northing.
        gpkg: The mark layer GeoPackage, such as mark_ln12.gpkg.
    """
    query = (
        "SELECT m.objekttyp, m.geom FROM mark AS m JOIN rtree_mark_geom AS r ON m.fid = r.id "
        "WHERE r.minx <= ? AND r.maxx >= ? AND r.miny <= ? AND r.maxy >= ?"
    )
    found: list[str | None] = []
    with sqlite3.connect(gpkg) as con:
        for east, north in places.tolist():
            rows = con.execute(query, (east, east, north, north))
            found.append(
                next(
                    (kind for kind, blob in rows if shapely.intersects_xy(shapely.from_wkb(gpkg_wkb(blob)), east, north)),
                    None,
                )
            )
    return found


def near_water(places: np.ndarray, gpkg: Path, distance: float) -> np.ndarray:
    """Which places have water on today's map within a distance in metres, from the mark layer."""
    near = np.zeros(len(places), dtype=bool)
    for i, (east, north) in enumerate(places.tolist()):
        box = (east - distance, north - distance, east + distance, north + distance)
        point = shapely.Point(east, north)
        near[i] = any(shapely.dwithin(water, point, distance) for water in water_polygons(gpkg, box))
    return near


def confirmed_places(places: np.ndarray, points: np.ndarray, match_m: float) -> np.ndarray:
    """Which places are matched, one to one, to a point of the report within a distance in metres."""
    confirmed = np.zeros(len(places), dtype=bool)
    if len(places) and len(points):
        confirmed[match_pairs(places, points, match_m)[0]] = True
    return confirmed


def compare_with_report(
    places: np.ndarray, on_map: np.ndarray, earlier: np.ndarray, later: np.ndarray, match_m: float, remains_m: float
) -> dict[str, int]:
    """Counts one sheet's places against the report's points from the 1940s and the 2000s.

    A place is confirmed when it is matched, one to one, to a 1940s point. It remains when the
    report has a 2000s point near it, whether or not it was matched.

    Args:
        places: (n, 2) SWEREF 99 TM positions of the map's places.
        on_map: Which of them have water on today's map.
        earlier: (k, 2) positions of the report's 1940s points.
        later: (m, 2) positions of the report's 2000s points.
        match_m: Largest distance in a match, in metres.
        remains_m: Largest distance to a 2000s point, in metres.

    Returns:
        The number of places, 1940s points and confirmed places, and for the places without water
        on today's map how many remain, are confirmed and gone, or have no point of either period.
    """
    confirmed, remains = confirmed_places(places, earlier, match_m), np.zeros(len(places), dtype=bool)
    if len(places) and len(later):
        remains = cKDTree(later).query(places)[0] <= remains_m
    off = ~np.asarray(on_map, dtype=bool)
    return {
        "places": len(places),
        "report_1940s": len(earlier),
        "confirmed": int(confirmed.sum()),
        "not_on_todays_map": int(off.sum()),
        "not_on_todays_map_remains": int((off & remains).sum()),
        "not_on_todays_map_confirmed_and_gone": int((off & confirmed & ~remains).sum()),
        "not_on_todays_map_no_point": int((off & ~confirmed & ~remains).sum()),
    }
