"""Extracts small-water positions per epoch from figure A.1 of Länsstyrelsen i Skåne (2005).

The figure draws one 5 x 5 km panel per sheet. Each small water is a marker glyph placed as
text in the font ESRIDefaultMarker: '#*' for the 1940s, '!(' for the 1980s and '")' for the
2000s. Panel frames are found in a high-resolution rendering; glyph centres are mapped linearly
to the RT90 sheet. Position accuracy is limited by the print: one point is about 33 m.
"""

import csv
from pathlib import Path

import numpy as np
import pymupdf

from skanska_smavatten.geo import RT90, SWEREF99TM, sheet_bounds_rt90, transform

MARKER_FONT = "ESRIDefaultMarker"
# Each symbol is two overlaid glyphs; one of each pair identifies the epoch.
MARKERS = {"*": "1940", "(": "1980", ")": "2000"}
DPI = 600


def find_frame(page: pymupdf.Page, label_bbox: pymupdf.Rect) -> tuple[float, float, float, float]:
    """Returns the panel frame (x0, y0, x1, y1) in points; the label sits right of the frame.

    A clip reaching 175 points left of the label, from 60 points above it to 175 points below,
    is rendered at DPI in grey. Rows and columns in which more than half the pixels are darker
    than 100 are taken as frame lines. The outermost columns are the frame's sides. The top and
    bottom are the pair of rows whose distance differs least from the frame's width, and among
    pairs within 2 points of it, the pair whose top is closest to the label's top. On most pages
    the label is level with the frame's top; on page 61 it sits up to about 46 points lower.

    Args:
        page: PDF page holding the panel.
        label_bbox: Bounding box of the sheet code label, in PDF points.

    Returns:
        The frame's left, top, right and bottom edges in PDF points, y increasing downwards.

    Raises:
        RuntimeError: If fewer than two lines are found in either direction.
    """
    clip = pymupdf.Rect(label_bbox.x0 - 175, label_bbox.y0 - 60, label_bbox.x0 + 2, label_bbox.y0 + 175)
    scale = DPI / 72
    pix = page.get_pixmap(dpi=DPI, clip=clip, colorspace=pymupdf.csGRAY)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width) < 100
    cols = np.flatnonzero(img.mean(axis=0) > 0.5)
    rows = np.flatnonzero(img.mean(axis=1) > 0.5)

    def runs(idx: np.ndarray) -> list[float]:
        """Mean index of each run of consecutive indices."""
        groups = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        return [float(g.mean()) for g in groups if len(g)]

    xs, ys = runs(cols), runs(rows)
    if len(xs) < 2 or len(ys) < 2:
        raise RuntimeError(f"No frame found near {label_bbox}")
    x0, x1 = clip.x0 + xs[0] / scale, clip.x0 + xs[-1] / scale
    lines = [clip.y0 + y / scale for y in ys]
    pairs = [(top, bottom) for i, top in enumerate(lines) for bottom in lines[i + 1 :]]
    fit = [p for p in pairs if abs((p[1] - p[0]) - (x1 - x0)) <= 2]
    if fit:
        top, bottom = min(fit, key=lambda p: abs(p[0] - label_bbox.y0))
    else:
        top, bottom = min(pairs, key=lambda p: abs((p[1] - p[0]) - (x1 - x0)))
    return x0, top, x1, bottom


def extract(pdf: Path) -> list[dict]:
    """Returns one row per marker: sheet, epoch, page, position on the page and in SWEREF 99 TM.

    Args:
        pdf: Path to the 2005 report.

    Returns:
        One dict per marker with the keys sheet (code), epoch ('1940', '1980' or '2000'), page
        (1-based), x_pt and y_pt (glyph centre in PDF points, rounded to 0.01) and easting and
        northing (SWEREF 99 TM metres, rounded to 0.1 m). No offset is applied.
    """
    doc = pymupdf.open(pdf)
    rows: list[dict] = []
    for page in doc:
        words = page.get_text("words")
        labels = [
            w
            for w in words
            if len(w[4]) == 4 and w[4][0].isdigit() and w[4][2].isdigit() and w[4][1] in "CDE" and w[4][3].isalpha()
        ]
        if not labels:
            continue
        raw = page.get_text("rawdict")
        glyphs = []
        for block in raw["blocks"]:
            for line in block.get("lines", []):
                for span in line["spans"]:
                    if span["font"] != MARKER_FONT:
                        continue
                    for ch in span["chars"]:
                        if ch["c"] in MARKERS:
                            x0, y0, x1, y1 = ch["bbox"]
                            glyphs.append(((x0 + x1) / 2, (y0 + y1) / 2, MARKERS[ch["c"]]))
        for w in labels:
            code = w[4]
            try:
                fx0, fy0, fx1, fy1 = find_frame(page, pymupdf.Rect(w[:4]))
            except RuntimeError:
                continue  # a sheet code in body text or a table, not a panel label
            if not 120 < fx1 - fx0 < 160 or abs((fy1 - fy0) - (fx1 - fx0)) > 2:
                continue  # not a square map panel
            west, south, east, north = sheet_bounds_rt90(code)
            for gx, gy, epoch in glyphs:
                if not (fx0 - 1 <= gx <= fx1 + 1 and fy0 - 1 <= gy <= fy1 + 1):
                    continue
                e_rt = west + (gx - fx0) / (fx1 - fx0) * (east - west)
                n_rt = north - (gy - fy0) / (fy1 - fy0) * (north - south)
                e_sw, n_sw = transform(e_rt, n_rt, RT90, SWEREF99TM)
                rows.append(
                    {
                        "sheet": code,
                        "epoch": epoch,
                        "page": page.number + 1,
                        "x_pt": round(gx, 2),
                        "y_pt": round(gy, 2),
                        "easting": round(e_sw, 1),
                        "northing": round(n_sw, 1),
                    }
                )
    return rows


# Printed points sit off Lund's photographs by a constant amount, fixed on sheet 2D9h
# (docs/baseline_protocol.md) and confirmed on 3D4g and 3D6i.
OFFSET_M = (15.0, -44.0)


def load_points(points_csv: Path, sheet: str, epoch: str, apply_offset: bool = True) -> np.ndarray:
    """Reference points of one sheet and epoch as an (n, 2) array of SWEREF 99 TM coordinates.

    Args:
        points_csv: CSV written by write_points.
        sheet: Economic map sheet code.
        epoch: '1940', '1980' or '2000'.
        apply_offset: Whether to add OFFSET_M to every point.

    Returns:
        (n, 2) array of easting, northing in metres; (0, 2) when the sheet and epoch have no
        points.
    """
    with points_csv.open(encoding="utf-8") as fh:
        pts = np.array(
            [
                (float(r["easting"]), float(r["northing"]))
                for r in csv.DictReader(fh)
                if r["sheet"] == sheet and r["epoch"] == epoch
            ]
        ).reshape(-1, 2)
    return pts + np.array(OFFSET_M) if apply_offset else pts


def write_points(rows: list[dict], path: Path) -> None:
    """Writes extracted rows as CSV.

    Args:
        rows: Rows as returned by extract. The header is taken from the first row's keys.
        path: Output file; missing parent directories are created.

    Raises:
        ValueError: If there are no rows. A file already at path is then left as it is.
    """
    if not rows:
        raise ValueError(f"no reference points to write to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
