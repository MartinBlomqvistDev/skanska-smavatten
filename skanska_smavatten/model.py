"""Centre detection of small waters: heatmap targets, a small U-Net, focal loss, prediction and matching."""

import numpy as np
import torch
from scipy.ndimage import maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from torch import nn

from skanska_smavatten.sheets import SheetData

CHIP = 256
SIGMA_PX = 5.0


def render_heatmap(points: np.ndarray, shape: tuple[int, int], sigma: float = SIGMA_PX) -> np.ndarray:
    """Gaussian heatmap with value 1 at the pixel nearest each (row, col) point."""
    heat = np.zeros(shape, dtype=np.float32)
    rr, cc = np.mgrid[: shape[0], : shape[1]]
    for r, c in points:
        r0, r1 = max(int(r - 3 * sigma), 0), min(int(r + 3 * sigma) + 2, shape[0])
        c0, c1 = max(int(c - 3 * sigma), 0), min(int(c + 3 * sigma) + 2, shape[1])
        if r0 >= r1 or c0 >= c1:
            continue
        g = np.exp(-((rr[r0:r1, c0:c1] - r) ** 2 + (cc[r0:r1, c0:c1] - c) ** 2) / (2 * sigma**2))
        heat[r0:r1, c0:c1] = np.maximum(heat[r0:r1, c0:c1], g)
        ri, ci = round(r), round(c)
        if 0 <= ri < shape[0] and 0 <= ci < shape[1]:
            heat[ri, ci] = 1.0
    return heat


def normalise(chip: np.ndarray) -> np.ndarray:
    """Scales a chip to zero mean and unit standard deviation over its valid pixels."""
    x = chip.astype(np.float32)
    valid = chip > 0
    if valid.sum() < 16:
        return np.zeros_like(x)
    mean, std = x[valid].mean(), x[valid].std() + 1e-3
    return np.where(valid, (x - mean) / std, 0.0).astype(np.float32)


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Four-level U-Net with one input band and one output logit per pixel."""

    def __init__(self, base: int = 16) -> None:
        super().__init__()
        widths = [base, base * 2, base * 4, base * 8]
        self.down = nn.ModuleList()
        c = 1
        for w in widths:
            self.down.append(_block(c, w))
            c = w
        self.bottom = _block(c, c * 2)
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        c = c * 2
        for w in reversed(widths):
            self.up.append(nn.ConvTranspose2d(c, w, 2, stride=2))
            self.dec.append(_block(w * 2, w))
            c = w
        self.head = nn.Conv2d(c, 1, 1)
        nn.init.constant_(self.head.bias, -4.0)  # start near the background rate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for block in self.down:
            x = block(x)
            skips.append(x)
            x = nn.functional.max_pool2d(x, 2)
        x = self.bottom(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips), strict=True):
            x = dec(torch.cat([up(x), skip], dim=1))
        return self.head(x)


def focal_loss(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Penalty-reduced focal loss for centre heatmaps, averaged over the number of centres."""
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = (target >= 1.0).float() * mask
    neg = (1 - pos) * mask
    pos_loss = torch.log(p) * (1 - p) ** 2 * pos
    neg_loss = torch.log(1 - p) * p**2 * (1 - target) ** 4 * neg
    return -(pos_loss.sum() + neg_loss.sum()) / pos.sum().clamp(min=1.0)


@torch.no_grad()
def predict_sheet(model: nn.Module, data: SheetData, stride: int = 192, batch: int = 16) -> np.ndarray:
    """Probability heatmap over the whole sheet, averaging overlapping windows with a tent weight."""
    model.eval()
    h, w = data.image.shape
    acc = np.zeros((h, w), dtype=np.float32)
    weight = np.zeros((h, w), dtype=np.float32)
    ramp = np.minimum(np.arange(CHIP) + 1, CHIP - np.arange(CHIP)).astype(np.float32)
    tent = np.outer(ramp, ramp) / ramp.max() ** 2
    rows = list(range(0, max(h - CHIP, 0) + 1, stride))
    cols = list(range(0, max(w - CHIP, 0) + 1, stride))
    if rows[-1] != h - CHIP:
        rows.append(h - CHIP)
    if cols[-1] != w - CHIP:
        cols.append(w - CHIP)
    windows = [(r, c) for r in rows for c in cols]
    for i in range(0, len(windows), batch):
        part = windows[i : i + batch]
        x = np.stack([normalise(data.image[r : r + CHIP, c : c + CHIP]) for r, c in part])[:, None]
        prob = torch.sigmoid(model(torch.from_numpy(x))).numpy()[:, 0]
        for (r, c), pr in zip(part, prob, strict=True):
            acc[r : r + CHIP, c : c + CHIP] += pr * tent
            weight[r : r + CHIP, c : c + CHIP] += tent
    return acc / np.maximum(weight, 1e-6)


def find_peaks(heat: np.ndarray, mask: np.ndarray, threshold: float, min_distance_px: int = 15) -> np.ndarray:
    """Local maxima above threshold inside mask, as (row, col, score) rows sorted by score."""
    local_max = heat == maximum_filter(heat, size=min_distance_px)
    rr, cc = np.nonzero(local_max & (heat > threshold) & mask)
    values = heat[rr, cc]
    order = np.argsort(-values, kind="stable")
    peaks = np.stack([rr[order], cc[order], values[order]], axis=1).astype(np.float32).reshape(-1, 3)
    # Equal neighbouring maxima both pass the filter; keep the first of any pair closer than the distance.
    tree = cKDTree(peaks[:, :2]) if len(peaks) else None
    keep = np.ones(len(peaks), dtype=bool)
    for i in range(len(peaks)):
        if keep[i]:
            for j in tree.query_ball_point(peaks[i, :2], r=min_distance_px - 1e-6):
                if j > i:
                    keep[j] = False
    return peaks[keep]


def match_count(detections: np.ndarray, references: np.ndarray, radius: float) -> int:
    """Largest one-to-one matching of detections to references within radius (same units)."""
    if len(detections) == 0 or len(references) == 0:
        return 0
    d = np.hypot(*(detections[:, None, :2] - references[None, :, :2]).transpose(2, 0, 1))
    cost = np.where(d <= radius, d, 1e6)
    rows, cols = linear_sum_assignment(cost)
    return int((cost[rows, cols] <= radius).sum())


def scores(n_det: int, n_ref: int, tp: int) -> dict[str, float]:
    """Precision, recall and F1 from counts."""
    precision = tp / n_det if n_det else 0.0
    recall = tp / n_ref if n_ref else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}
