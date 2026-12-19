from fractions import Fraction

import numpy as np
import pytest

from skanska_smavatten.crop import Window, choose_window, eligible_windows, in_window, windows_on_sheet


def test_in_window_uses_the_edges_of_the_window_pixels() -> None:
    # Pixel centres sit at integers, so a window of 20 pixels from 0 covers [-0.5, 19.5).
    points = np.array([[-0.5, 0.0], [19.4, 19.4], [19.5, 3.0], [3.0, -0.6]])
    assert in_window(points, 0, 0, 20).tolist() == [True, True, False, False]


def test_windows_on_sheet_skips_the_mask_edge_and_buildings() -> None:
    mask = np.ones((40, 40), dtype=bool)
    mask[:, 35:] = False  # windows reaching column 35 leave the sheet
    blocked = np.zeros(mask.shape, dtype=bool)
    blocked[25, 5] = True  # a building in the lower left window
    forest = np.zeros(mask.shape, dtype=bool)
    forest[:10, :20] = True  # half of the upper left window
    points = np.array([[2.0, 3.0], [19.4, 19.4], [19.9, 3.0], [5.0, 25.0]])
    found = np.array([True, False, True, True])
    windows = list(windows_on_sheet("s1", mask, points, found, forest, blocked, size=20, step=10))
    # Origins at column 20 reach the unmasked columns; the building rules out (10, 0) and (20, 0).
    assert [(w.row, w.col) for w in windows] == [(0, 0), (0, 10), (10, 10), (20, 10)]
    # (19.9, 3.0) rounds to row 20, which is not a pixel of the window at row 0.
    assert windows[0] == Window("s1", 0, 0, 20, 2, 1, 0.5)
    assert (windows[2].reports, windows[2].found) == (1, 0)


def test_eligible_windows_need_forest_in_range_and_a_hit_and_a_miss() -> None:
    windows = [
        Window("a", 0, 0, 800, 4, 4, 0.2),  # all found
        Window("a", 0, 250, 800, 4, 0, 0.2),  # none found
        Window("a", 0, 500, 800, 4, 1, 0.04),  # too little forest
        Window("a", 0, 750, 800, 4, 1, 0.51),  # too much forest
        Window("a", 0, 1000, 800, 4, 1, 0.05),
        Window("a", 0, 1250, 800, 4, 3, 0.5),
    ]
    assert eligible_windows(windows, 0.05, 0.5) == windows[4:]


def test_choose_window_takes_the_share_closest_to_the_target() -> None:
    windows = [
        Window("a", 0, 0, 800, 4, 4, 0.2),  # finds all: not eligible
        Window("a", 0, 250, 800, 4, 1, 0.2),  # 1/4
        Window("b", 0, 0, 800, 7, 5, 0.07),  # 5/7
        Window("b", 0, 250, 800, 3, 2, 0.01),  # 2/3, but too little forest
    ]
    assert choose_window(windows, Fraction(201, 311), 0.05, 0.5) == windows[2]
    with pytest.raises(ValueError):
        choose_window(windows[:1], Fraction(201, 311), 0.05, 0.5)


def test_choose_window_breaks_an_exact_tie_on_more_points_then_order() -> None:
    # 2/5 and 8/10 lie exactly 1/5 from 3/5; in floating point the first looks closer.
    windows = [Window("a", 0, 0, 800, 5, 2, 0.1), Window("a", 0, 250, 800, 10, 8, 0.1)]
    assert choose_window(windows, Fraction(3, 5), 0.05, 0.5) == windows[1]
    windows = [Window("a", 0, 0, 800, 2, 1, 0.1), Window("a", 0, 250, 800, 4, 2, 0.1), Window("b", 0, 0, 800, 4, 2, 0.1)]
    assert choose_window(windows, Fraction(1, 2), 0.05, 0.5) == windows[1]
