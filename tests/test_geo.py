import pytest

from skanska_smavatten.geo import (
    RT90,
    SWEREF99TM,
    WGS84,
    inside_sheet,
    sheet_bbox_sweref,
    sheet_bounds_rt90,
    transform,
)


def test_sheet_bounds_match_lantmateriet_world_file() -> None:
    # The .tfw of 133_3e1d75_0_b2.tif puts the top-left pixel at E 1415000.5, N 6209999.5.
    assert sheet_bounds_rt90("3e1d") == (1_415_000, 6_205_000, 1_420_000, 6_210_000)


def test_sheet_code_is_case_insensitive() -> None:
    assert sheet_bounds_rt90("3D4g") == sheet_bounds_rt90("3d4g")


@pytest.mark.parametrize("code", ["3D4", "XD4g", "3K4g", "3D4z", "0D4g"])
def test_malformed_codes_fail(code: str) -> None:
    with pytest.raises(ValueError):
        sheet_bounds_rt90(code)


def test_kristianstad_town_sheet_contains_the_town() -> None:
    # Kristianstad's centre, about 56.03 N 14.156 E, lies on sheet 3D2j.
    e, n = transform(14.156, 56.030, WGS84, SWEREF99TM)
    assert inside_sheet("3D2j", e, n)
    assert not inside_sheet("3D2i", e, n)


def test_round_trip_is_sub_centimetre() -> None:
    e, n = transform(1_382_500, 6_222_500, RT90, SWEREF99TM)
    back = transform(e, n, SWEREF99TM, RT90)
    assert back == pytest.approx((1_382_500, 6_222_500), abs=1e-2)  # datum shift in RT90 gives a few mm


def test_bbox_contains_sheet_centre() -> None:
    w, s, e, n = sheet_bbox_sweref("2D9h")
    ce, cn = transform(1_387_500, 6_197_500, RT90, SWEREF99TM)
    assert w < ce < e and s < cn < n
    assert 5_000 <= e - w < 5_100 and 5_000 <= n - s < 5_100
