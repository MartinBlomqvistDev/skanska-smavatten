"""Choice of the window that a published figure shows, by a fixed rule.

pipeline/14_then_and_now.py uses it to pick one window of a test sheet, so that the window is not
picked by hand: it is the eligible window whose share of report points found lies closest to the
model's pooled recall.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction

import numpy as np


@dataclass(frozen=True)
class Window:
    """A square window of a sheet and what lies in it.

    Attributes:
        sheet: Economic map sheet code.
        row: Top row of the window in the sheet's 1 m grid.
        col: Left column of the window.
        size: Side of the window in pixels (metres).
        reports: Report points inside the window.
        found: Of these, the points the model found.
        forest: Share of the window's pixels that are forest today.
    """

    sheet: str
    row: int
    col: int
    size: int
    reports: int
    found: int
    forest: float


def in_window(points: np.ndarray, row: int, col: int, size: int) -> np.ndarray:
    """Which (row, col) points lie on the pixels of a square window.

    Pixel centres sit at integer coordinates, so the window's pixels cover
    [origin - 0.5, origin + size - 0.5) in each direction.

    Args:
        points: (n, 2) array of (row, col) pixel coordinates.
        row: Top row of the window.
        col: Left column of the window.
        size: Side of the window in pixels.

    Returns:
        Boolean array of length n.
    """
    r, c = points[:, 0], points[:, 1]
    return (r >= row - 0.5) & (r < row + size - 0.5) & (c >= col - 0.5) & (c < col + size - 0.5)


def windows_on_sheet(
    sheet: str,
    mask: np.ndarray,
    points: np.ndarray,
    found: np.ndarray,
    forest: np.ndarray,
    blocked: np.ndarray,
    size: int,
    step: int,
) -> Iterator[Window]:
    """The windows of one sheet that lie wholly inside its mask and touch no building.

    Args:
        sheet: Economic map sheet code.
        mask: Boolean sheet mask.
        points: (n, 2) report points as (row, col) pixel coordinates.
        found: Boolean flag per point: found by the model.
        forest: Boolean raster, True where today's land cover is forest.
        blocked: Boolean raster, True on pixels a building touches.
        size: Side of a window in pixels.
        step: Distance between window origins in pixels.

    Yields:
        The windows in row, then column order, with the points that in_window places on them.
    """
    rows, cols = mask.shape
    for r0 in range(0, rows - size + 1, step):
        for c0 in range(0, cols - size + 1, step):
            win = (slice(r0, r0 + size), slice(c0, c0 + size))
            if not mask[win].all() or blocked[win].any():
                continue
            inside = in_window(points, r0, c0, size)
            yield Window(sheet, r0, c0, size, int(inside.sum()), int(found[inside].sum()), float(forest[win].mean()))


def eligible_windows(windows: list[Window], min_forest: float, max_forest: float) -> list[Window]:
    """The windows that may be shown: forest share in [min_forest, max_forest], and the model
    found at least one of the window's report points and missed at least one.

    Args:
        windows: Candidate windows.
        min_forest: Lowest forest share allowed.
        max_forest: Highest forest share allowed.

    Returns:
        The eligible windows, in the given order.
    """
    return [w for w in windows if min_forest <= w.forest <= max_forest and 1 <= w.found < w.reports]


def choose_window(windows: list[Window], target: Fraction, min_forest: float, max_forest: float) -> Window:
    """The window that the figure rule selects.

    Of the eligible windows (eligible_windows), the one whose share of report points found is
    closest to target is selected; a tie goes to the window with more report points, then to
    the first in the given order. Shares are compared as exact fractions, so a tie is a tie.

    Args:
        windows: Candidate windows, in sheet, row and column order.
        target: Model 2's pooled recall on the test sheets, as matched over references.
        min_forest: Lowest forest share allowed.
        max_forest: Highest forest share allowed.

    Returns:
        The selected window.

    Raises:
        ValueError: If no window is eligible.
    """
    eligible = eligible_windows(windows, min_forest, max_forest)
    if not eligible:
        raise ValueError("No window is eligible")
    return min(eligible, key=lambda w: (abs(Fraction(w.found, w.reports) - target), -w.reports))
