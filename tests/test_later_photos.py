from pathlib import Path

import numpy as np
import pytest
import rasterio
from affine import Affine

from skanska_smavatten.geo import RT90, SWEREF99TM, sheet_bbox_sweref, sheet_bounds_rt90, transform
from skanska_smavatten.later_photos import (
    SourceWindow,
    later_sheet,
    load_window_file,
    metre_grid,
    mutual_pairs,
    onto_grid,
    photo_faults,
    photo_items,
    print_offset,
    read_window,
    rt90_window,
    save_window,
    without_blank_areas,
)
from skanska_smavatten.sheets import MARGIN_M, SheetData, sheet_mask

SHEET = "2D9h"
WEST, SOUTH, EAST, NORTH = sheet_bounds_rt90(SHEET)


def _item(item_id: str, dx: int, dy: int, year: int, kind: str = "pan", crs: str = "EPSG:3021") -> dict:
    """A historical orthophoto dx, dy sheets from SHEET."""
    west, south = WEST + 5000 * dx, SOUTH + 5000 * dy
    box = [west, south, west + 5000, south + 5000]
    asset = {"href": f"https://example.org/{item_id}.tif", "proj:bbox": box, "proj:code": crs}
    return {"id": item_id, "assets": {"data": asset}, "properties": {"flygar": year, "spektraltyp": kind}}


def test_photo_items_takes_the_own_file_and_the_nearest_year_of_each_neighbour() -> None:
    features = [
        _item("own", 0, 0, 1999),
        _item("own_rgb", 0, 0, 2002, kind="rgb"),
        _item("own_1996", 0, 0, 1996),  # outside the years
        _item("east_1998", 1, 0, 1998),
        _item("east_2000", 1, 0, 2000),  # a tie: the earlier year wins
        _item("north_2002", 0, 1, 2002),
        _item("north_1998", 0, 1, 1998),
        _item("far", 2, 0, 1999),
    ]
    assert [i["id"] for i in photo_items(features, SHEET, 1998, 2002)] == ["own", "east_1998", "north_1998"]


def test_photo_items_takes_the_own_file_of_a_given_year() -> None:
    features = [_item("own_1995", 0, 0, 1995), _item("own_1996", 0, 0, 1996), _item("east_1995", 1, 0, 1995)]
    assert [i["id"] for i in photo_items(features, SHEET, 1995, 1996, 1996)] == ["own_1996", "east_1995"]
    with pytest.raises(ValueError, match="has 0 orthophotos from 1997"):
        photo_items(features, SHEET, 1995, 1998, 1997)


def test_metre_grid_covers_the_sheet_and_its_margin_on_whole_metres() -> None:
    (rows, cols), grid = metre_grid(SHEET)
    west, south, east, north = sheet_bbox_sweref(SHEET, MARGIN_M)
    assert (grid.a, grid.e) == (1, -1) and grid.c == int(grid.c) and grid.f == int(grid.f)
    assert 0 <= west - grid.c < 1 and 0 <= grid.f - north < 1
    assert 0 <= grid.c + cols - east < 1 and 0 <= south - (grid.f - rows) < 1
    assert sheet_mask(SHEET, (rows, cols), grid).sum() == pytest.approx(24.97e6, rel=1e-3)  # 5 x 5 km in RT90


def test_photo_items_refuses_a_missing_or_ambiguous_file_and_another_system() -> None:
    with pytest.raises(ValueError, match="has 0 orthophotos"):
        photo_items([_item("east", 1, 0, 1999)], SHEET, 1998, 2002)
    with pytest.raises(ValueError, match="has 2 orthophotos"):
        photo_items([_item("a", 0, 0, 1999), _item("b", 0, 0, 2001)], SHEET, 1998, 2002)
    with pytest.raises(ValueError, match="same sheet and year"):
        photo_items([_item("own", 0, 0, 1999), _item("a", 1, 0, 1998), _item("b", 1, 0, 1998)], SHEET, 1998, 2002)
    with pytest.raises(ValueError, match="not RT90"):
        photo_items([_item("own", 0, 0, 1999, crs="EPSG:3006")], SHEET, 1998, 2002)


def _write(path: Path, west: float, north: float, data: np.ndarray, pixel: float, nodata: int | None = None) -> str:
    profile = {"driver": "GTiff", "height": data.shape[0], "width": data.shape[1], "count": 1, "dtype": "uint8"}
    with rasterio.open(
        path, "w", crs=RT90, transform=Affine(pixel, 0, west, 0, -pixel, north), nodata=nodata, compress="deflate", **profile
    ) as dst:
        dst.write(data, 1)
    return str(path)


def test_read_window_joins_the_files_and_tells_dark_water_from_missing_photograph(tmp_path: Path) -> None:
    size = 500  # 10 m pixels keep the 5 km files small
    own = np.full((size, size), 100, np.uint8)
    own[:, -1] = 0  # black, and no nodata mark: photographed
    east = np.full((size, size), 200, np.uint8)
    east[:, 1] = 0  # marked as missing
    hrefs = {
        "own": _write(tmp_path / "own.tif", WEST, NORTH, own, 10),
        "east": _write(tmp_path / "east.tif", EAST, NORTH, east, 10, nodata=0),
    }
    bounds = (EAST - 30, NORTH - 40, EAST + 30, NORTH + 20)
    window = read_window(hrefs, SHEET, bounds, 10, opener=rasterio.open)
    assert window.items == ("own", "east")
    assert window.transform == Affine(10, 0, EAST - 30, 0, -10, NORTH + 20)
    assert not window.covered[:2].any()  # north of both files
    assert (window.photo[2:] == [100, 100, 0, 200, 0, 200]).all()
    assert (window.covered[2:] == [True, True, True, True, False, True]).all()

    path = tmp_path / "out" / "w.tif"
    save_window(path, window, {"years": "1999,1998"})
    back, tags = load_window_file(path)
    assert np.array_equal(back.photo, window.photo) and np.array_equal(back.covered, window.covered)
    assert (back.transform, back.items, tags["years"]) == (window.transform, window.items, "1999,1998")
    assert [p.name for p in path.parent.iterdir()] == ["w.tif"]


def test_read_window_refuses_a_file_of_another_extent_or_pixel_size(tmp_path: Path) -> None:
    data = np.full((500, 500), 9, np.uint8)
    shifted = _write(tmp_path / "shifted.tif", WEST + 10, NORTH, data, 10)
    with pytest.raises(ValueError, match="not sheet"):
        read_window({"own": shifted}, SHEET, (WEST, SOUTH, EAST, NORTH), 10, opener=rasterio.open)
    own = _write(tmp_path / "own.tif", WEST, NORTH, data, 10)
    with pytest.raises(ValueError, match="pixels of"):
        read_window({"own": own}, SHEET, (WEST, SOUTH, EAST, NORTH), 5, opener=rasterio.open)


def _grid(size: int = 120) -> tuple[tuple[int, int], Affine]:
    """A 1 m SWEREF 99 TM grid inside SHEET, off the whole metres as the prepared sheets are."""
    east, north = transform(WEST + 2500, SOUTH + 2500, RT90, SWEREF99TM)
    return (size, size), Affine(1, 0, round(east) + 0.3, 0, -1, round(north) + 0.6)


@pytest.mark.parametrize(("pixel", "resampling"), [(1.0, "bilinear"), (0.5, "average")])
def test_onto_grid_puts_a_ramp_in_the_right_place(pixel: float, resampling: str) -> None:
    shape, tr = _grid()
    west, south, east, north = rt90_window(shape, tr)
    rows, cols = round((north - south) / pixel), round((east - west) / pixel)
    # Grey levels follow the RT90 coordinates, so each target pixel's value is known from its centre.
    x = west + (np.arange(cols) + 0.5) * pixel
    y = north - (np.arange(rows) + 0.5) * pixel
    ramp = 60 + (x[None, :] - west) + 0.5 * (y[:, None] - south)
    window = SourceWindow(
        ramp.round().astype(np.uint8), np.ones((rows, cols), bool), Affine(pixel, 0, west, 0, -pixel, north), ()
    )
    grey, valid = onto_grid(window, shape, tr, resampling)
    assert valid.all()
    for r, c in ((0, 0), (0, 119), (60, 31), (119, 0), (119, 119)):
        e, n = transform(tr.c + c + 0.5, tr.f - r - 0.5, SWEREF99TM, RT90)
        assert abs(float(grey[r, c]) - (60 + (e - west) + 0.5 * (n - south))) <= 1.1, (r, c)


def test_onto_grid_keeps_black_water_and_leaves_missing_photograph_out() -> None:
    shape, tr = _grid()
    west, south, east, north = rt90_window(shape, tr)
    rows, cols = round(north - south), round(east - west)
    photo, covered = np.zeros((rows, cols), np.uint8), np.ones((rows, cols), bool)
    covered[:, : cols // 2] = False
    grey, valid = onto_grid(SourceWindow(photo, covered, Affine(1, 0, west, 0, -1, north), ()), shape, tr, "bilinear")
    assert (grey[valid] == 1).all() and (grey[~valid] == 0).all()
    assert not valid[:, :50].any() and valid[:, 70:].all()


def test_without_blank_areas_drops_large_zero_areas_and_keeps_small_ones() -> None:
    photo, covered = np.full((40, 40), 90, np.uint8), np.ones((40, 40), bool)
    photo[:, :5] = 0  # 200 pixels of 0.5 m: 50 m2
    photo[20:26, 20:26] = 0  # 9 m2
    covered[0, 30] = False
    window = SourceWindow(photo, covered, Affine(0.5, 0, 0, 0, -0.5, 0), ("a",))
    out = without_blank_areas(window, 50)
    assert not out.covered[:, :5].any() and not out.covered[0, 30]
    assert out.covered.sum() == covered.sum() - 200
    assert np.array_equal(without_blank_areas(window, 51).covered, covered)
    assert np.array_equal(out.photo, photo) and out.items == ("a",)


def _photo_1940() -> SheetData:
    """A coarse stand-in for a prepared sheet: 100 m pixels over the sheet."""
    corner = transform(WEST, NORTH, RT90, SWEREF99TM)
    tr = Affine(100, 0, corner[0] - 200, 0, -100, corner[1] + 200)
    image = np.full((54, 54), 120, np.uint8)
    image[:, ::2] = 80
    mask = sheet_mask(SHEET, image.shape, tr)
    return SheetData(SHEET, image, mask, tr, np.zeros((0, 2)), (15.0, -44.0), False)


def test_later_sheet_shifts_the_points_and_masks_the_uncovered_part() -> None:
    old = _photo_1940()
    grey = old.image.copy()
    grey[:, 40:] = 0
    printed = np.array([[old.transform.c + 1050.0, old.transform.f - 2050.0]])
    later = later_sheet(old, grey, printed, (100.0, -200.0))
    assert later.points == pytest.approx(np.array([[22.0, 11.0]]))
    assert later.offset_m == (100.0, -200.0) and not later.offset_measured
    assert np.array_equal(later.mask, old.mask & (grey > 0))
    with pytest.raises(ValueError, match="shape"):
        later_sheet(old, grey[1:], printed, (0, 0))


def test_photo_faults_names_the_failed_checks() -> None:
    old = _photo_1940()
    good = photo_faults(old, later_sheet(old, old.image, np.zeros((0, 2)), (0, 0)), 0.95, 10)
    assert good["faults"] == [] and good["share_of_1940s_cover"] == good["share_of_sheet"] == 1.0
    assert good["grey_sd"] == pytest.approx(20, abs=0.1)
    half = old.image.copy()
    half[:27] = 0
    assert photo_faults(old, later_sheet(old, half, np.zeros((0, 2)), (0, 0)), 0.95, 10)["faults"] == ["coverage"]
    flat = np.full_like(old.image, 7)
    assert photo_faults(old, later_sheet(old, flat, np.zeros((0, 2)), (0, 0)), 0.95, 10)["faults"] == ["grey levels"]
    empty = photo_faults(old, later_sheet(old, np.zeros_like(flat), np.zeros((0, 2)), (0, 0)), 0.95, 10)
    assert empty["faults"] == ["coverage", "grey levels"]


def test_mutual_pairs_keeps_only_each_others_nearest() -> None:
    a = np.array([[0.0, 0.0], [10.0, 0.0], [500.0, 0.0]])
    b = np.array([[12.0, 0.0], [600.0, 0.0]])
    i, j = mutual_pairs(a, b, 50)
    assert (i.tolist(), j.tolist()) == ([1], [0])  # a[0] is nearer b[0] than b[1], but b[0] has a[1]
    assert len(mutual_pairs(a, np.zeros((0, 2)), 50)[0]) == 0


def test_print_offset_finds_a_shift_common_to_the_sheets() -> None:
    rng = np.random.default_rng(3)
    sheets = []
    for _ in range(3):
        water = rng.uniform(0, 5000, (40, 2))
        printed = np.concatenate([water[:25] - [11, -31] + rng.normal(0, 2, (25, 2)), rng.uniform(0, 5000, (10, 2))])
        sheets.append((printed, water))
    offset, pairs, distance = print_offset(sheets, 50)
    assert offset == pytest.approx((11, -31), abs=1.5)
    assert pairs >= 70 and distance < 4
    with pytest.raises(ValueError, match="no printed point"):
        print_offset([(np.zeros((1, 2)), np.full((1, 2), 900.0))], 50)


def test_read_window_closes_every_file(tmp_path: Path) -> None:
    opened = []
    path = _write(tmp_path / "own.tif", WEST, NORTH, np.full((500, 500), 9, np.uint8), 10)

    def opener(href: str):
        opened.append(rasterio.open(href))
        return opened[-1]

    read_window({"own": path}, SHEET, (WEST, SOUTH, EAST, NORTH), 10, opener=opener)
    assert all(src.closed for src in opened)
