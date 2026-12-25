import sqlite3
import struct
from pathlib import Path

import pytest

from skanska_smavatten.place_names import PlaceName, merge_labels, nearest_town, read_labels


def _label(name: str, easting: float, northing: float, town: bool = False, size: int = 10) -> PlaceName:
    return PlaceName(name=name, easting=easting, northing=northing, town=town, size=size)


def test_read_labels_uses_the_whole_name_and_skips_other_texts(tmp_path: Path) -> None:
    path = tmp_path / "text.gpkg"
    blob = b"GP\x00\x01" + struct.pack("<i", 3006) + struct.pack("<BIdd", 1, 1, 400000.0, 6200000.0)
    with sqlite3.connect(path) as con:
        con.execute("CREATE TABLE textobjekt (geom BLOB, text TEXT, detaljtyp TEXT, regtext TEXT, thojd INTEGER)")
        rows = [(blob, "Gärds", "BEBTÄTTX", "Gärds Köpinge", 20), (blob, "Mossen", "SANKTX", "Mossen", 10)]
        con.executemany("INSERT INTO textobjekt VALUES (?, ?, ?, ?, ?)", rows)
    assert read_labels(path) == [_label("Gärds Köpinge", 400000.0, 6200000.0, town=True, size=20)]


def test_merge_labels_joins_one_town_and_keeps_two_farms_apart() -> None:
    town = [_label("Lund", 0, 0, town=True, size=30), _label("Lund", 4000, 0, town=True, size=30)]
    farms = [_label("Nygård", 0, 0), _label("Nygård", 4000, 0)]
    assert merge_labels(town) == [_label("Lund", 2000, 0, town=True, size=30)]
    assert merge_labels(farms) == farms


def test_merge_labels_follows_a_chain_whatever_the_order() -> None:
    chain = [_label("By", 0, 0), _label("By", 1800, 0), _label("By", 900, 0)]
    assert merge_labels(chain) == [_label("By", 900, 0)]


def test_merge_labels_puts_a_place_at_its_largest_label() -> None:
    merged = merge_labels([_label("Vä", 0, 0, size=10), _label("Vä", 500, 0, size=20)])
    assert merged == [_label("Vä", 500, 0, size=20)]


def test_nearest_town_skips_the_place_itself() -> None:
    places = [_label("Lund", 0, 0, town=True), _label("Dalby", 9000, 0, town=True), _label("Hardeberga", 5000, 0)]
    assert nearest_town(places) == ["Dalby", "Lund", "Dalby"]


def test_a_place_name_cannot_be_changed() -> None:
    with pytest.raises(ValueError, match="frozen"):
        _label("Lund", 0, 0).name = "Malmö"
