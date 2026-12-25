"""Names of towns, villages and farms from Topografi 10, for the search on the map page."""

import sqlite3
from pathlib import Path

import numpy as np
import shapely
from pydantic import BaseModel, ConfigDict

from skanska_smavatten.landcover import gpkg_wkb

# detaljtyp in the text layer: names of built-up areas, and of villages, hamlets and farms.
TOWN, SETTLEMENT = "BEBTÄTTX", "BEBTX"
# Labels of one name closer than this belong to one place. A large town has several labels.
SAME_TOWN_M = 5000.0
SAME_SETTLEMENT_M = 1000.0


class PlaceName(BaseModel):
    """A named place in SWEREF 99 TM, with the size of its largest label on the map."""

    model_config = ConfigDict(frozen=True)

    name: str
    easting: float
    northing: float
    town: bool
    size: int


def read_labels(gpkg: Path) -> list[PlaceName]:
    """Every label of a built-up area, village, hamlet or farm in the text layer.

    Args:
        gpkg: The text layer GeoPackage, such as text_ln12.gpkg, in SWEREF 99 TM.

    Returns:
        One entry per label. A name that is split over several labels gives several entries with
        the whole name.
    """
    with sqlite3.connect(gpkg) as con:
        query = "SELECT regtext, text, detaljtyp, thojd, geom FROM textobjekt WHERE detaljtyp IN (?, ?)"
        rows = con.execute(query, (TOWN, SETTLEMENT)).fetchall()
    points = shapely.from_wkb([gpkg_wkb(row[4]) for row in rows])
    return [
        PlaceName(name=whole or part, easting=p.x, northing=p.y, town=kind == TOWN, size=size)
        for (whole, part, kind, size, _), p in zip(rows, points, strict=True)
    ]


def merge_labels(labels: list[PlaceName]) -> list[PlaceName]:
    """One entry per place, from labels that repeat or split its name.

    Labels of the same name are joined when a chain of them lies closer than SAME_TOWN_M, for two
    labels of a town, or SAME_SETTLEMENT_M otherwise. The place is at the mean of its largest labels.

    Args:
        labels: The labels, in any order.

    Returns:
        The places, sorted by name and position.
    """
    by_name: dict[str, list[PlaceName]] = {}
    for label in labels:
        by_name.setdefault(label.name, []).append(label)
    places = []
    for same in by_name.values():
        groups: list[list[PlaceName]] = []
        for label in same:
            near = [g for g in groups if any(_same_place(label, other) for other in g)]
            groups = [g for g in groups if g not in near] + [[label, *(other for g in near for other in g)]]
        places += [_joined(g) for g in groups]
    return sorted(places, key=lambda p: (p.name, p.easting, p.northing))


def nearest_town(places: list[PlaceName]) -> list[str]:
    """The nearest built-up area with another name, for each place.

    Args:
        places: The places of merge_labels, at least two towns with different names among them.

    Returns:
        A town name per place, in the same order.
    """
    towns = [p for p in places if p.town]
    at = np.array([(t.easting, t.northing) for t in towns])
    names = np.array([t.name for t in towns])
    nearest = []
    for p in places:
        distance = np.hypot(at[:, 0] - p.easting, at[:, 1] - p.northing)
        nearest.append(str(names[np.where(names == p.name, np.inf, distance).argmin()]))
    return nearest


def _same_place(a: PlaceName, b: PlaceName) -> bool:
    limit = SAME_TOWN_M if a.town and b.town else SAME_SETTLEMENT_M
    return float(np.hypot(a.easting - b.easting, a.northing - b.northing)) < limit


def _joined(group: list[PlaceName]) -> PlaceName:
    size = max(label.size for label in group)
    largest = [label for label in group if label.size == size]
    return PlaceName(
        name=group[0].name,
        easting=float(np.mean([label.easting for label in largest])),
        northing=float(np.mean([label.northing for label in largest])),
        town=any(label.town for label in group),
        size=size,
    )
