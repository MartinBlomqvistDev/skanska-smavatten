import importlib.util
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pytest
from affine import Affine
from rasterio.enums import MaskFlags
from rasterio.io import MemoryFile

from skanska_smavatten import relief as relief_module
from skanska_smavatten.relief import (
    ReliefData,
    grid_bounds,
    high_pass,
    items_covering,
    load_relief,
    mosaic_onto_grid,
    read_credentials,
    save_relief,
    search_features,
    search_items,
)
from skanska_smavatten.sheets import SheetData, save_sheet

NODATA = -9999.0


def _plane(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return 50 + 0.03 * (x - 1000) - 0.02 * (y - 2000)


def _tile(stack: ExitStack, x0: float, y0: float, size: int = 100, hole: tuple[slice, slice] | None = None):
    """An open in-memory GeoTIFF of size x size pixels at 1 m holding _plane, with an optional nodata hole."""
    rows, cols = np.mgrid[0:size, 0:size]
    data = _plane(x0 + cols + 0.5, y0 - rows - 0.5).astype(np.float32)
    if hole is not None:
        data[hole] = NODATA
    mem = stack.enter_context(MemoryFile())
    profile = {
        "driver": "GTiff",
        "width": size,
        "height": size,
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:3006",
        "transform": Affine(1, 0, x0, 0, -1, y0),
        "nodata": NODATA,
    }
    with mem.open(**profile) as dst:
        dst.write(data, 1)
    return stack.enter_context(mem.open())


class _Recording:
    """Wraps an open raster and records the windows it is read with."""

    def __init__(self, ds) -> None:
        self.ds = ds
        self.windows = []

    def __getattr__(self, name: str):
        return getattr(self.ds, name)

    def read(self, *args, window=None, **kwargs):
        self.windows.append(window)
        return self.ds.read(*args, window=window, **kwargs)


def _centres(shape: tuple[int, int], tr: Affine) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = np.mgrid[0 : shape[0], 0 : shape[1]]
    return tr.c + (cols + 0.5) * tr.a, tr.f + (rows + 0.5) * tr.e


def test_grid_bounds() -> None:
    assert grid_bounds((20, 30), Affine(1, 0, 100.5, 0, -1, 500.25)) == (100.5, 480.25, 130.5, 500.25)


def test_mosaic_interpolates_across_a_tile_edge_onto_a_sheet_grid() -> None:
    # A sheet grid whose origin is off the terrain model's whole metres, as the prepared sheets' are.
    tr = Affine(1, 0, 1050.3, 0, -1, 2080.6)
    sheet = SheetData("0X0x", np.ones((50, 100), np.uint8), np.ones((50, 100), bool), tr, np.zeros((0, 2)), (0, 0), False)
    with ExitStack() as stack:
        west, east = _tile(stack, 1000, 2100), _tile(stack, 1100, 2100)
        values, valid = mosaic_onto_grid([west, east], sheet.image.shape, sheet.transform)
    x, y = _centres(sheet.image.shape, sheet.transform)
    assert valid.all()
    assert values == pytest.approx(_plane(x, y), abs=1e-4)  # bilinear interpolation of a plane is exact


def test_mosaic_reads_only_the_window_it_needs() -> None:
    tr = Affine(1, 0, 1050.3, 0, -1, 2080.6)
    with ExitStack() as stack:
        west = _Recording(_tile(stack, 1000, 2100))
        east = _Recording(_tile(stack, 1100, 2100))
        far = _Recording(_tile(stack, 5000, 2100))
        mosaic_onto_grid([west, east, far], (50, 100), tr)
    # Centres x 1050.8 to 1149.8 need source columns 50 to 150, rows 19 to 69 (y 2080.1 to 2031.1).
    (w,) = west.windows
    (e,) = east.windows
    assert (w.col_off, w.width, w.row_off, w.height) == (50, 50, 19, 51)
    assert (e.col_off, e.width, e.row_off, e.height) == (0, 51, 19, 51)
    assert far.windows == []


def test_mosaic_on_the_source_grid_returns_the_source_pixels() -> None:
    with ExitStack() as stack:
        values, valid = mosaic_onto_grid([_tile(stack, 1000, 2100)], (10, 10), Affine(1, 0, 1020, 0, -1, 2070))
    x, y = _centres((10, 10), Affine(1, 0, 1020, 0, -1, 2070))
    assert valid.all()
    assert values == pytest.approx(_plane(x, y), abs=1e-4)


def test_mosaic_marks_pixels_next_to_nodata_and_outside_the_tiles_invalid() -> None:
    tr = Affine(1, 0, 1050.3, 0, -1, 2080.6)
    with ExitStack() as stack:
        hole = (slice(30, 40), slice(20, 30))  # source rows 30-39, cols 20-29 of the east tile
        values, valid = mosaic_onto_grid([_tile(stack, 1000, 2100), _tile(stack, 1100, 2100, hole=hole)], (50, 160), tr)
    x, y = _centres((50, 160), tr)
    in_hole = (x > 1120) & (x < 1130) & (y < 2070) & (y > 2060)
    near_hole = (x > 1118) & (x < 1132) & (y < 2072) & (y > 2058)
    beyond = x > 1199.5  # needs a source pixel east of the last tile
    assert not valid[in_hole].any()
    assert not valid[beyond].any()
    assert valid[~near_hole & ~beyond].all()
    assert values[valid] == pytest.approx(_plane(x, y)[valid], abs=1e-4)
    assert (values[~valid] == 0).all()


def test_mosaic_respects_an_internal_mask_without_nodata() -> None:
    rows, cols = np.mgrid[0:100, 0:100]
    data = _plane(1000 + cols + 0.5, 2100 - rows - 0.5).astype(np.float32)
    mask = np.full((100, 100), 255, np.uint8)
    mask[30:40, 20:30] = 0  # source rows 30-39, cols 20-29: y 2070 to 2060, x 1020 to 1030
    profile = {"driver": "GTiff", "width": 100, "height": 100, "count": 1, "dtype": "float32"}
    profile |= {"crs": "EPSG:3006", "transform": Affine(1, 0, 1000, 0, -1, 2100)}
    tr = Affine(1, 0, 1005.3, 0, -1, 2090.6)
    with MemoryFile() as mem:
        with mem.open(**profile) as dst:
            dst.write(data, 1)
            dst.write_mask(mask)
        with mem.open() as src:
            assert src.nodata is None and MaskFlags.per_dataset in src.mask_flag_enums[0]
            values, valid = mosaic_onto_grid([src], (60, 90), tr)
    x, y = _centres((60, 90), tr)
    assert not valid[(x > 1020) & (x < 1030) & (y < 2070) & (y > 2060)].any()
    assert valid[(x < 1018) | (x > 1032) | (y > 2072) | (y < 2058)].all()
    assert values[valid] == pytest.approx(_plane(x, y)[valid], abs=1e-4)


def test_mosaic_rejects_sources_off_the_grid_and_a_rotated_target() -> None:
    with ExitStack() as stack:
        a, b = _tile(stack, 1000, 2100), _tile(stack, 1100.5, 2100)
        with pytest.raises(ValueError):
            mosaic_onto_grid([a, b], (10, 10), Affine(1, 0, 1050, 0, -1, 2080))
        with pytest.raises(ValueError):
            mosaic_onto_grid([a], (10, 10), Affine(1, 0.1, 1050, 0, -1, 2080))


def test_high_pass_gives_a_bowl_a_negative_centre_and_a_slope_no_relief() -> None:
    # The Gaussian reaches 100 px (4 sigma), so rows and columns 100 to 400 see no grid edge.
    rows, cols = np.mgrid[0:501, 0:501]
    slope = 40 + 0.05 * cols - 0.02 * rows
    bowl = 2 * np.exp(-((cols - 250) ** 2 + (rows - 250) ** 2) / (2 * 6**2))
    valid = np.ones(slope.shape, bool)
    relief = high_pass((slope - bowl).astype(np.float32), valid, 25)
    assert relief.dtype == np.float32
    assert relief[250, 250] < -1.5
    assert relief[250, 250] == relief[100:401, 100:401].min()
    assert np.abs(relief[100:401, 100:161]).max() < 0.01  # the slope at least 90 px from the bowl
    flat = high_pass(slope.astype(np.float32), valid, 25)
    assert np.abs(flat[100:401, 100:401]).max() < 1e-3


def test_high_pass_keeps_nodata_out_of_the_smoothing() -> None:
    elevation = np.full((200, 200), 30.0, np.float32)
    valid = np.ones(elevation.shape, bool)
    valid[:, 120:] = False  # the sea
    elevation[:, 120:] = np.nan
    elevation[:5, 120:] = NODATA
    relief = high_pass(elevation, valid, 25)
    assert np.isfinite(relief).all()
    assert np.abs(relief[valid]).max() < 1e-4  # flat land stays flat up to the coast
    assert (relief[~valid] == 0).all()


def test_high_pass_of_an_empty_mask_is_zero() -> None:
    relief = high_pass(np.full((5, 5), np.nan, np.float32), np.zeros((5, 5), bool), 25)
    assert (relief == 0).all()


def _item(item_id: str, bbox: list[float], code: str = "EPSG:5845") -> dict:
    return {
        "id": item_id,
        "assets": {"data": {"href": f"https://example.org/{item_id}.tif", "proj:bbox": bbox, "proj:code": code}},
        "properties": {},
    }


def test_items_covering_filters_on_the_projected_extent_and_sorts() -> None:
    items = [
        _item("615_43", [430000, 6150000, 440000, 6160000]),
        _item("615_42", [420000, 6150000, 430000, 6160000]),
        _item("615_44", [440000, 6150000, 450000, 6160000]),
        _item("615_42", [420000, 6150000, 430000, 6160000]),
    ]
    kept = items_covering(items, (425000.5, 6151000.5, 431000.5, 6152000.5))
    assert [i["id"] for i in kept] == ["615_42", "615_43"]
    with pytest.raises(ValueError):
        items_covering([_item("x", [0, 0, 1, 1], code="EPSG:4326")], (0, 0, 1, 1))


def test_items_covering_reads_proj_epsg_and_three_dimensional_extents() -> None:
    old_style = {
        "id": "615_42",
        "assets": {"data": {"href": "https://example.org/615_42.tif"}},
        "properties": {"proj:epsg": 5845, "proj:bbox": [420000, 6150000, -10, 430000, 6160000, 200]},
    }
    far = {**old_style, "id": "615_44", "properties": {"proj:epsg": 5845, "proj:bbox": [440000, 6150000, 450000, 6160000]}}
    assert [i["id"] for i in items_covering([old_style, far], (425000.5, 6151000.5, 431000.5, 6152000.5))] == ["615_42"]
    with pytest.raises(ValueError, match="EPSG:4326"):
        items_covering([{**old_style, "properties": {"proj:epsg": 4326}}], (0, 0, 1, 1))
    with pytest.raises(ValueError, match="5 numbers"):
        items_covering([{**old_style, "properties": {"proj:bbox": [0, 0, 1, 1, 2]}}], (0, 0, 1, 1))


def test_search_items_follows_pages_and_sends_a_wgs84_box(monkeypatch: pytest.MonkeyPatch) -> None:
    urls = []
    pages = {
        "first": {
            "features": [_item("615_42", [420000, 6150000, 430000, 6160000])],
            "links": [{"rel": "next", "href": "second"}],
        },
        "second": {"features": [_item("615_43", [430000, 6150000, 440000, 6160000])], "links": []},
    }

    def fake_get_json(url: str) -> dict:
        urls.append(url)
        return pages["second"] if url == "second" else pages["first"]

    monkeypatch.setattr(relief_module, "_get_json", fake_get_json)
    items = search_items((425000.0, 6151000.0, 431000.0, 6152000.0))
    assert [i["id"] for i in items] == ["615_42", "615_43"]
    assert urls[0].startswith("https://api.lantmateriet.se/stac-hojd/v1/search?collections=dtm-cog&bbox=")
    lon0, lat0, lon1, lat1 = (float(v) for v in urls[0].split("bbox=")[1].split("&")[0].replace("%2C", ",").split(","))
    assert 13 < lon0 < lon1 < 14.5 and 55 < lat0 < lat1 < 56
    assert urls[1] == "second"


def test_search_features_without_a_collection_searches_every_collection(monkeypatch: pytest.MonkeyPatch) -> None:
    urls = []

    def fake_get_json(url: str) -> dict:
        urls.append(url)
        return {"features": [_item("x", [0, 0, 1, 1], "EPSG:3021")], "links": []}

    monkeypatch.setattr(relief_module, "_get_json", fake_get_json)
    features = search_features((425000.0, 6151000.0, 431000.0, 6152000.0), "https://example.org/stac")
    assert [f["id"] for f in features] == ["x"]  # returned unfiltered, whatever its coordinate system
    assert urls[0].startswith("https://example.org/stac/search?bbox=")
    assert "collections" not in urls[0]


def test_read_credentials_from_file_and_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LM_USER", raising=False)
    monkeypatch.delenv("LM_PASSWORD", raising=False)
    env = tmp_path / ".env"
    env.write_text("# login\nLM_USER=alice\n\nLM_PASSWORD='p=q'\n", encoding="utf-8")
    assert read_credentials(env) == ("alice", "p=q")
    monkeypatch.setenv("LM_PASSWORD", "from-env")
    assert read_credentials(env) == ("alice", "from-env")
    monkeypatch.delenv("LM_PASSWORD")
    env.write_text("LM_USER=alice\n", encoding="utf-8")
    with pytest.raises(KeyError, match="LM_PASSWORD"):
        read_credentials(env)


def test_read_credentials_from_a_file_with_a_byte_order_mark(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LM_USER", raising=False)
    monkeypatch.delenv("LM_PASSWORD", raising=False)
    env = tmp_path / ".env"
    env.write_bytes("LM_USER=alice\nLM_PASSWORD=secret\n".encode("utf-8-sig"))
    assert read_credentials(env) == ("alice", "secret")


def test_save_and_load_relief_round_trip(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    data = ReliefData(
        "2D0f",
        rng.normal(0, 1, (4, 5)).astype(np.float32),
        rng.random((4, 5)) > 0.3,
        Affine(1, 0, 425773.72, 0, -1, 6152202.04),
        25.0,
        ("614_42", "615_42"),
    )
    save_relief(data, tmp_path / "relief" / "2D0f.npz")
    back = load_relief(tmp_path / "relief" / "2D0f.npz")
    assert back.sheet == "2D0f" and back.sigma_m == 25.0 and back.items == data.items
    assert back.transform == data.transform
    assert back.relief.dtype == np.float32
    assert np.array_equal(back.relief, data.relief) and np.array_equal(back.valid, data.valid)


def _relief(sheet: str = "2D0f", fill: float = 0.0) -> ReliefData:
    return ReliefData(sheet, np.full((4, 5), fill, np.float32), np.ones((4, 5), bool), Affine.identity(), 25.0, ("a",))


def test_save_relief_keeps_the_old_file_when_a_write_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "2D0f.npz"
    save_relief(_relief(fill=1.0), path)

    def broken_savez(fh, **arrays) -> None:
        fh.write(b"PK partial")
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez", broken_savez)
    with pytest.raises(OSError):
        save_relief(_relief(fill=2.0), path)
    assert (load_relief(path).relief == 1.0).all()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["2D0f.npz"]


def test_relief_step_redoes_a_sheet_without_a_log_entry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = importlib.util.spec_from_file_location("relief_step", "pipeline/10_relief.py")
    step = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(step)
    calls = []

    def fake_relief_for_grid(shape, transform, sigma_m):
        calls.append(shape)
        return np.full(shape, -1.0, np.float32), np.ones(shape, bool), ("615_42",)

    monkeypatch.setattr(step, "relief_for_grid", fake_relief_for_grid)
    monkeypatch.setattr(step, "read_credentials", lambda env: ("user", "password"))
    sheet = SheetData(
        "2D0f", np.ones((6, 7), np.uint8), np.ones((6, 7), bool), Affine(1, 0, 0, 0, -1, 0), np.zeros((0, 2)), (0, 0), False
    )
    save_sheet(sheet, tmp_path / "prep" / "2D0f.npz")
    out = tmp_path / "relief"
    save_relief(_relief(), out / "2D0f.npz")  # a file from a run cut short before its log entry
    argv = [
        "10_relief.py",
        "2D0f",
        "--config",
        "config/model_v2.yaml",
        "--prepared",
        str(tmp_path / "prep"),
        "--out",
        str(out),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    step.main()
    assert calls == [(6, 7)]
    assert load_relief(out / "2D0f.npz").relief.shape == (6, 7)
    step.main()
    assert calls == [(6, 7)]  # skipped the second time
