import csv
from collections import defaultdict
from pathlib import Path

import pymupdf
import pytest

from skanska_smavatten.reference import find_frame


def _page_with_frames(frames: list[tuple[float, float, float, float]]) -> pymupdf.Page:
    page = pymupdf.open().new_page(width=595, height=842)
    for frame in frames:
        page.draw_rect(pymupdf.Rect(*frame), color=(0, 0, 0), width=1)
    return page


def test_frame_level_with_its_label() -> None:
    # Most pages: the label is level with the frame's top; panels touch the one below.
    page = _page_with_frames([(110.0, 98.4, 260.2, 248.6), (110.0, 254.9, 260.2, 405.1)])
    frame = find_frame(page, pymupdf.Rect(268.4, 99.0, 293.7, 112.3))
    assert frame == pytest.approx((110.0, 98.4, 260.2, 248.6), abs=0.3)


def test_frame_above_its_label_as_on_page_61() -> None:
    # Page 61: panels of 132 points, rows 5.5 points apart, label up to about 46 points below the top.
    rows = [(143.3, 275.3), (280.8, 413.0), (418.5, 550.5)]
    page = _page_with_frames([(109.0, top, 240.6, bottom) for top, bottom in rows])
    assert find_frame(page, pymupdf.Rect(254.3, 302.3, 279.6, 315.6)) == pytest.approx((109.0, 280.8, 240.6, 413.0), abs=0.3)
    assert find_frame(page, pymupdf.Rect(254.3, 464.3, 279.6, 477.6)) == pytest.approx((109.0, 418.5, 240.6, 550.5), abs=0.3)


def test_table_a3_matches_the_printed_totals() -> None:
    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    sheets = set()
    with Path("config/reference_a3.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            sheets.add(row["sheet"])
            totals[row["epoch"]][0] += int(row["count"])
            totals[row["epoch"]][1] += int(row["area_m2"])
    assert len(sheets) == 30
    assert totals == {"1940": [2529, 3403586], "1980": [1143, 3184915], "2000": [1400, 3710006]}
