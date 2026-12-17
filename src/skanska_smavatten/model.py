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
    """Gaussian heatmap with value 1 at the pixel nearest each (row, col) point.

    Each Gaussian is drawn within about 3 sigma of its point; where Gaussians overlap the
    maximum is kept.

    Args:
        points: (n, 2) array of (row, col) pixel coordinates, which may lie outside the raster.
        shape: (rows, cols) of the heatmap.
        sigma: Gaussian standard deviation in pixels.

    Returns:
        float32 array of the given shape with values in [0, 1].
    """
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


def normalise(chip: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """Scales a chip of one band to zero mean and unit standard deviation over its valid pixels.

    Args:
        chip: 2-D chip of one band: the photo in grey levels, 0 where there is no photo, or the
            relief band in metres.
        valid: Boolean array of the same shape, True where the band has data. None takes the
            photo's rule: valid where chip > 0.

    Returns:
        float32 array of the same shape, 0 at invalid pixels, and all zeros when fewer than 16
        pixels are valid.
    """
    x = chip.astype(np.float32)
    valid = chip > 0 if valid is None else valid
    if valid.sum() < 16:
        return np.zeros_like(x)
    mean, std = x[valid].mean(), x[valid].std() + 1e-3
    return np.where(valid, (x - mean) / std, 0.0).astype(np.float32)


def chip_bands(
    image: np.ndarray, relief: tuple[np.ndarray, np.ndarray] | None, r0: int, c0: int, size: int = CHIP
) -> np.ndarray:
    """The normalised input bands of one window, the photo first and the relief band second.

    Each band is normalised on its own with normalise, as protocol 2 sets for variant B.

    Args:
        image: Photo of the sheet, uint8, 0 where there is no photo.
        relief: The sheet's relief band and its validity mask on the photo's grid, or None for
            the photo alone.
        r0: First row of the window.
        c0: First column of the window.
        size: Side of the window in pixels.

    Returns:
        float32 array of shape (bands, size, size), with one band without relief and two with it.
    """
    bands = [normalise(image[r0 : r0 + size, c0 : c0 + size])]
    if relief is not None:
        band, valid = relief
        bands.append(normalise(band[r0 : r0 + size, c0 : c0 + size], valid[r0 : r0 + size, c0 : c0 + size]))
    return np.stack(bands)


def _block(c_in: int, c_out: int) -> nn.Sequential:
    """Two 3 x 3 convolutions, each followed by batch normalisation and ReLU."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Four-level U-Net with one output logit per pixel.

    The output bias starts at -4, so initial probabilities are near the background rate.

    Args:
        base: Channels at the first level; each level below doubles them.
        bands: Input bands: 1 for the photo, 2 for the photo and the relief band.

    Attributes:
        down: Encoder blocks, base to 8 * base channels.
        bottom: Bottleneck block with 16 * base channels.
        up: Transposed convolutions that double the resolution on the way up.
        dec: Decoder blocks applied after each skip connection.
        head: 1 x 1 convolution to one logit channel.
    """

    def __init__(self, base: int = 16, bands: int = 1) -> None:
        super().__init__()
        widths = [base, base * 2, base * 4, base * 8]
        self.down = nn.ModuleList()
        c = bands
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
        """Runs the network on a batch of normalised chips.

        Args:
            x: (batch, bands, H, W) float tensor, with H and W divisible by 16.

        Returns:
            (batch, 1, H, W) tensor of logits.
        """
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
    """Penalty-reduced focal loss for centre heatmaps, averaged over the number of centres.

    Pixels where the target is 1 are centres. Other pixels are negatives, down-weighted by
    (1 - target)^4 near a centre. Pixels where mask is 0 do not count.

    Args:
        logits: Model output, any shape.
        target: Heatmap targets in [0, 1], same shape as logits.
        mask: 1 where the loss counts and 0 elsewhere, same shape as logits.

    Returns:
        Scalar loss: the summed loss divided by the number of centres inside the mask, or by 1
        when there are none.
    """
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = (target >= 1.0).float() * mask
    neg = (1 - pos) * mask
    pos_loss = torch.log(p) * (1 - p) ** 2 * pos
    neg_loss = torch.log(1 - p) * p**2 * (1 - target) ** 4 * neg
    return -(pos_loss.sum() + neg_loss.sum()) / pos.sum().clamp(min=1.0)


@torch.no_grad()
def predict_sheet(
    model: nn.Module,
    data: SheetData,
    stride: int = 192,
    batch: int = 16,
    relief: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Probability heatmap over the whole sheet, averaging overlapping windows with a tent weight.

    Windows of CHIP x CHIP pixels start every stride pixels, with a last one flush with the far
    edge where the stride does not land there; each is normalised on its own. Puts the model in
    eval mode and runs it on the device its parameters are on.

    Args:
        model: Trained network mapping (batch, bands, CHIP, CHIP) chips to logits.
        data: Sheet whose image is predicted; at least CHIP pixels in each dimension.
        stride: Step between window origins in pixels.
        batch: Windows per forward pass.
        relief: The sheet's relief band and validity mask on the image grid, for a network
            trained on both bands; None for the photo alone.

    Returns:
        float32 array of the image's (rows, cols) shape with probabilities in [0, 1].
    """
    model.eval()
    device = next(model.parameters()).device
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
        x = np.stack([chip_bands(data.image, relief, r, c) for r, c in part])
        prob = torch.sigmoid(model(torch.from_numpy(x).to(device))).cpu().numpy()[:, 0]
        for (r, c), pr in zip(part, prob, strict=True):
            acc[r : r + CHIP, c : c + CHIP] += pr * tent
            weight[r : r + CHIP, c : c + CHIP] += tent
    return acc / np.maximum(weight, 1e-6)


def find_peaks(heat: np.ndarray, mask: np.ndarray, threshold: float, min_distance_px: int = 15) -> np.ndarray:
    """Local maxima above threshold inside mask, as (row, col, score) rows sorted by score.

    A pixel is a local maximum when it equals the maximum of the min_distance_px square window
    around it. Peaks are then taken highest first, ties in row-major order, and each kept peak
    removes the later peaks closer than min_distance_px.

    Args:
        heat: 2-D probability heatmap.
        mask: Boolean array of the same shape; peaks outside it are dropped.
        threshold: Peaks must exceed this value.
        min_distance_px: Window side and minimum distance between peaks, in pixels.

    Returns:
        (k, 3) float32 array of row, col and heatmap value, highest value first.
    """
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


def match_pairs(detections: np.ndarray, references: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Largest one-to-one matching of detections to references within radius (same units), as index pairs.

    A linear sum assignment in which pairs farther apart than radius cost 1e6, so it takes as many
    pairs as possible and, among those matchings, one with the smallest summed distance.

    Args:
        detections: (n, >=2) array; the first two columns are the position.
        references: (m, >=2) array; the first two columns are the position.
        radius: Largest distance at which a pair counts as matched.

    Returns:
        Indices into detections and into references of the matched pairs, as two int arrays of
        equal length; both empty when either input is empty.
    """
    if len(detections) == 0 or len(references) == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    d = np.hypot(*(detections[:, None, :2] - references[None, :, :2]).transpose(2, 0, 1))
    cost = np.where(d <= radius, d, 1e6)
    rows, cols = linear_sum_assignment(cost)
    ok = cost[rows, cols] <= radius
    return rows[ok], cols[ok]


def match_count(detections: np.ndarray, references: np.ndarray, radius: float) -> int:
    """Number of pairs in the matching match_pairs finds.

    Args:
        detections: (n, >=2) array; the first two columns are the position.
        references: (m, >=2) array; the first two columns are the position.
        radius: Largest distance at which a pair counts as matched.

    Returns:
        Number of matched pairs; 0 when either array is empty.
    """
    return len(match_pairs(detections, references, radius)[0])


def scores(n_det: int, n_ref: int, tp: int) -> dict[str, float]:
    """Precision, recall and F1 from counts.

    Args:
        n_det: Number of detections.
        n_ref: Number of reference points.
        tp: Number of matched pairs.

    Returns:
        Dict with the keys precision, recall and f1; each is 0.0 when its denominator is 0.
    """
    precision = tp / n_det if n_det else 0.0
    recall = tp / n_ref if n_ref else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}
