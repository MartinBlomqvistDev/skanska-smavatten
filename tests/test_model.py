import numpy as np
import pytest
import torch
from affine import Affine
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from skanska_smavatten.geo import RT90, SWEREF99TM, sheet_bounds_rt90, transform
from skanska_smavatten.model import (
    CHIP,
    UNet,
    chip_bands,
    find_peaks,
    focal_loss,
    match_count,
    match_pairs,
    normalise,
    predict_sheet,
    render_heatmap,
    scores,
)
from skanska_smavatten.sheets import SheetData, sheet_mask


def test_heatmap_peaks_at_each_point() -> None:
    heat = render_heatmap(np.array([[10.2, 20.7], [40.0, 40.0]]), (64, 64))
    assert heat[10, 21] == 1.0 and heat[40, 40] == 1.0
    assert (heat == 1.0).sum() == 2
    assert heat[10, 31] < 0.2


def test_heatmap_ignores_points_far_outside() -> None:
    assert render_heatmap(np.array([[-100.0, -100.0]]), (32, 32)).sum() == 0


def test_normalise_skips_nodata() -> None:
    chip = np.zeros((32, 32), dtype=np.uint8)
    chip[:, 16:] = 100
    chip[0, 16] = 200
    x = normalise(chip)
    assert (x[:, :16] == 0).all()
    assert abs(float(x[:, 16:].mean())) < 1e-4


def test_normalise_uses_the_given_validity() -> None:
    band = np.linspace(-2.0, 2.0, 32 * 32, dtype=np.float32).reshape(32, 32)
    valid = np.ones((32, 32), bool)
    valid[:, :8] = False
    x = normalise(band, valid)
    assert (x[:, :8] == 0).all() and x[0, 8] < 0  # negative relief is valid data, unlike a 0 photo
    assert abs(float(x[valid].mean())) < 1e-4 and float(x[valid].std()) == pytest.approx(1.0, abs=1e-3)
    assert (normalise(band, np.zeros((32, 32), bool)) == 0).all()


def test_chip_bands_puts_the_photo_first_and_the_relief_second() -> None:
    rng = np.random.default_rng(0)
    image = rng.integers(1, 255, (40, 50), dtype=np.uint8)
    band = rng.normal(0, 1, (40, 50)).astype(np.float32)
    valid = rng.random((40, 50)) > 0.2
    photo = chip_bands(image, None, 3, 5, size=32)
    both = chip_bands(image, (band, valid), 3, 5, size=32)
    assert photo.shape == (1, 32, 32) and both.shape == (2, 32, 32)
    assert np.array_equal(photo[0], normalise(image[3:35, 5:37])) and np.array_equal(both[0], photo[0])
    assert np.array_equal(both[1], normalise(band[3:35, 5:37], valid[3:35, 5:37]))


@pytest.mark.parametrize("bands", [1, 2])
def test_unet_keeps_shape(bands: int) -> None:
    out = UNet(base=4, bands=bands)(torch.zeros(2, bands, 64, 64))
    assert out.shape == (2, 1, 64, 64)


def test_focal_loss_prefers_the_right_answer() -> None:
    target = torch.from_numpy(render_heatmap(np.array([[16.0, 16.0]]), (32, 32)))[None, None]
    mask = torch.ones_like(target)
    good = torch.where(target >= 1, torch.tensor(5.0), torch.tensor(-5.0))
    bad = -good
    assert focal_loss(good, target, mask) < focal_loss(bad, target, mask)
    assert focal_loss(bad, target, torch.zeros_like(mask)) == 0


def test_find_peaks_respects_threshold_mask_and_distance() -> None:
    heat = render_heatmap(np.array([[20.0, 20.0], [20.0, 25.0], [60.0, 60.0]]), (80, 80)) * 0.9
    mask = np.ones((80, 80), dtype=bool)
    mask[50:, 50:] = False
    peaks = find_peaks(heat, mask, threshold=0.5, min_distance_px=15)
    assert len(peaks) == 1
    assert tuple(peaks[0, :2]) in {(20.0, 20.0), (20.0, 25.0)}


def test_match_count_is_one_to_one() -> None:
    det = np.array([[0.0, 0.0], [1.0, 0.0], [100.0, 100.0]])
    ref = np.array([[0.5, 0.0], [200.0, 200.0]])
    assert match_count(det, ref, radius=25) == 1
    assert scores(3, 2, 1) == pytest.approx({"precision": 1 / 3, "recall": 0.5, "f1": 0.4})


def test_match_pairs_is_a_largest_matching() -> None:
    # Matching the closest pair first would leave the other detection without a reference.
    det_idx, ref_idx = match_pairs(np.array([[0.0, 0.0], [0.0, 30.0]]), np.array([[0.0, 10.0], [0.0, -20.0]]), 25)
    assert sorted(zip(det_idx.tolist(), ref_idx.tolist(), strict=True)) == [(0, 1), (1, 0)]
    rng = np.random.default_rng(0)
    for _ in range(200):
        det = rng.uniform(0, 100, (rng.integers(0, 15), 3))
        ref = rng.uniform(0, 100, (rng.integers(0, 15), 2))
        det_idx, ref_idx = match_pairs(det, ref, 25)
        within = np.hypot(*(det[:, None, :2] - ref[None, :, :]).transpose(2, 0, 1)) <= 25
        largest = (maximum_bipartite_matching(csr_matrix(within), perm_type="column") >= 0).sum() if within.size else 0
        assert len(det_idx) == len(ref_idx) == largest == match_count(det, ref, 25)
        assert len(set(det_idx)) == len(det_idx) and len(set(ref_idx)) == len(ref_idx)
        assert within[det_idx, ref_idx].all()


def test_sheet_mask_covers_the_sheet() -> None:
    w, s, e, n = sheet_bounds_rt90("2D9h")
    x0, y0 = transform(w, n, RT90, SWEREF99TM)
    tr = Affine(10, 0, x0 - 500, 0, -10, y0 + 500)
    mask = sheet_mask("2D9h", (620, 620), tr)
    assert mask.sum() * 100 == pytest.approx(25e6, rel=0.01)


def test_predict_sheet_covers_every_pixel() -> None:
    data = SheetData(
        "2D9h",
        np.full((300, 280), 100, np.uint8),
        np.ones((300, 280), bool),
        Affine.identity(),
        np.zeros((0, 2)),
        (0.0, 0.0),
        False,
    )
    heat = predict_sheet(UNet(base=4), data, stride=CHIP // 2)
    assert heat.shape == (300, 280)
    assert np.isfinite(heat).all() and (heat > 0).all()
    relief = (np.random.default_rng(0).normal(0, 1, (300, 280)).astype(np.float32), np.ones((300, 280), bool))
    heat = predict_sheet(UNet(base=4, bands=2), data, stride=CHIP // 2, relief=relief)
    assert heat.shape == (300, 280) and np.isfinite(heat).all()
