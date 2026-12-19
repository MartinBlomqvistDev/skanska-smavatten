from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pytest
import rasterio
from affine import Affine

from skanska_smavatten.orthophoto import collection_year, colour_items, colour_onto_grid, load_colour, save_colour


def _item(item_id: str, collection: str, bbox: list[float], kind: str = "rgbi") -> dict:
    return {
        "id": item_id,
        "collection": collection,
        "assets": {"data": {"href": f"https://example.org/{item_id}.tif", "proj:bbox": bbox, "proj:code": "EPSG:3006"}},
        "properties": {"spektraltyp": kind, "datetime": "2026-04-22T12:00:00Z"},
    }


def test_collection_year_reads_only_yearly_orthophoto_collections() -> None:
    assert collection_year("orto-a2-2026") == 2026
    assert collection_year("orto-grano-2024") == 2024
    assert collection_year("orto-dsm-cog") is None
    assert collection_year("orto-historiska-1940-1959") is None
    assert collection_year("dtm-cog") is None


def test_colour_items_takes_the_latest_year_that_covers_the_box() -> None:
    box = (390500.0, 6145500.0, 391500.0, 6146500.0)
    features = [
        _item("o_2026_east", "orto-a2-2026", [391000, 6145000, 393500, 6147500]),  # covers half the box
        _item("o_2024_west", "orto-a2-2024", [388500, 6145000, 391000, 6147500]),
        _item("o_2024_east", "orto-a2-2024", [391000, 6145000, 393500, 6147500]),
        _item("o_2024_far", "orto-a2-2024", [395000, 6145000, 397500, 6147500]),
        _item("dsm", "orto-dsm-cog", [380000, 6140000, 400000, 6160000]),
        _item("cir", "orto-a2-2025", [380000, 6140000, 400000, 6160000], kind="cir"),
    ]
    assert [i["id"] for i in colour_items(features, box)] == ["o_2024_east", "o_2024_west"]
    features.append(_item("o_2026_west", "orto-a2-2026", [388500, 6145000, 391000, 6147500]))
    assert [i["id"] for i in colour_items(features, box)] == ["o_2026_east", "o_2026_west"]
    with pytest.raises(ValueError, match="No colour orthophoto"):
        colour_items(features[4:6], box)


def test_save_and_load_colour_keep_the_pixels_transform_and_tags(tmp_path: Path) -> None:
    rgb = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    tr = Affine(0.5, 0.0, 387548.6, 0.0, -0.5, 6148738.2)
    path = tmp_path / "w.tif"
    save_colour(path, rgb, tr, {"items": "a,b", "dates": "2026-04-22"})
    back, tr_back, tags = load_colour(path)
    assert np.array_equal(back, rgb)
    assert tr_back.almost_equals(tr)
    assert (tags["items"], tags["dates"]) == ("a,b", "2026-04-22")
    assert not list(tmp_path.glob("*.partial.tif"))


def _tile(stack: ExitStack, path: Path, west: float, bands: np.ndarray, pixel: float = 0.2, nodata: int | None = None):
    """An open tile of shape (bands, rows, cols) with its north edge at 2020 m, like Lantmäteriet's RGBI tiles."""
    profile = {
        "driver": "GTiff",
        "width": bands.shape[2],
        "height": bands.shape[1],
        "count": bands.shape[0],
        "dtype": "uint8",
        "crs": "EPSG:3006",
        "transform": Affine(pixel, 0, west, 0, -pixel, 2020.0),
        "nodata": nodata,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(bands)
    return stack.enter_context(rasterio.open(path))


def _ramp(first: int, step: int, size: int = 100) -> np.ndarray:
    """Four bands that rise column by column; band 4 holds 250, which must never be read."""
    column = first + step * np.arange(size)
    bands = np.stack([column, column + 40, column + 80, np.full(size, 250 - first)])
    return np.repeat(bands[:, None, :], size, axis=1).astype(np.uint8)


def _area_mean(values: np.ndarray, west: float, left: float, right: float, pixel: float = 0.2) -> float:
    """Mean of one tile's column values over [left, right), each column weighted by its overlap."""
    edges = west + pixel * np.arange(len(values) + 1)
    overlap = np.clip(np.minimum(edges[1:], right) - np.maximum(edges[:-1], left), 0, None)
    return float((overlap * values).sum() / overlap.sum())


def test_colour_onto_grid_averages_each_tile_in_place(tmp_path: Path) -> None:
    west_bands, east_bands = _ramp(10, 1), _ramp(200, -1)
    with ExitStack() as stack:
        tiles = [_tile(stack, tmp_path / "w.tif", 1000.0, west_bands), _tile(stack, tmp_path / "e.tif", 1020.0, east_bands)]
        # The tiles meet at E 1020, which falls 0.8 into the 13th target column of 0.5 m.
        rgb, tr = colour_onto_grid(tiles, (1013.6, 2005.0, 1028.6, 2015.0), 0.5)
    assert rgb.shape == (20, 30, 3)
    assert tr == Affine(0.5, 0, 1013.6, 0, -0.5, 2015.0)
    assert (rgb == rgb[0]).all()  # the tiles do not change down a column
    for j in range(30):
        if j == 12:
            continue  # the column across the edge, taken from the west tile alone
        left, right = 1013.6 + 0.5 * j, 1014.1 + 0.5 * j
        tile_west, bands = (1000.0, west_bands) if right <= 1020.0 else (1020.0, east_bands)
        expected = [_area_mean(bands[b, 0].astype(float), tile_west, left, right) for b in range(3)]
        assert np.abs(rgb[0, j].astype(float) - expected).max() <= 1, j


def test_colour_onto_grid_takes_a_later_tile_where_the_first_has_no_data(tmp_path: Path) -> None:
    first = _ramp(30, 0)
    first[:, :, 50:] = 0  # the east half of the first tile is nodata
    with ExitStack() as stack:
        tiles = [
            _tile(stack, tmp_path / "a.tif", 1000.0, first, nodata=0),
            _tile(stack, tmp_path / "b.tif", 1000.0, _ramp(150, 0)),
        ]
        rgb, _ = colour_onto_grid(tiles, (1000.0, 2000.0, 1020.0, 2020.0), 0.5)
    assert (rgb[:, :20, 0] == 30).all()
    assert (rgb[:, 20:, 0] == 150).all()


def test_colour_onto_grid_refuses_an_empty_part_and_a_ragged_side(tmp_path: Path) -> None:
    with ExitStack() as stack:
        tile = _tile(stack, tmp_path / "t.tif", 1000.0, _ramp(90, 0))
        with pytest.raises(ValueError, match="empty"):
            colour_onto_grid([tile], (1010.0, 2000.0, 1030.0, 2010.0), 0.5)
        with pytest.raises(ValueError, match="multiples"):
            colour_onto_grid([tile], (1001.0, 2001.0, 1010.2, 2010.0), 0.5)


def test_save_colour_leaves_no_partial_file_when_the_write_fails(tmp_path: Path) -> None:
    path = tmp_path / "w.tif"
    with pytest.raises(ValueError):
        save_colour(path, np.zeros((4, 6, 2), np.uint8), Affine(0.5, 0, 0, 0, -0.5, 0), {})
    assert list(tmp_path.iterdir()) == []
