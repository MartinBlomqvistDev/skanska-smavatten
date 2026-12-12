import numpy as np
import pytest
from affine import Affine

from skanska_smavatten.baseline import BaselineConfig, detect, local_std, reject_reasons, size_class
from skanska_smavatten.geo import RT90, SWEREF99TM, sheet_bounds_rt90, transform

OPEN = {
    "background_sigma_m": 30,
    "dark_k": 4.0,
    "texture_window_m": 5,
    "min_area_m2": 25,
    "max_area_m2": 500_000,
    "min_solidity": 0.75,
    "min_circularity": 0.3,
    "max_elongation": 4.0,
    "min_contrast": 0.0,
    "max_texture": 99.0,
    "min_edge": 0.0,
    "min_surround_grey": 180.0,
    "max_surround_texture": 8.0,
}


def _field_with(shape: str) -> tuple[np.ndarray, Affine]:
    """A bright, noisy 400 m field in the middle of sheet 2D9h with one dark object."""
    rng = np.random.default_rng(0)
    img = rng.normal(200, 2, (400, 400))
    yy, xx = np.mgrid[:400, :400]
    if shape == "disc":
        img[(yy - 200) ** 2 + (xx - 200) ** 2 < 10**2] = 60
    else:  # a ditch: 3 m wide, 200 m long
        img[199:202, 100:300] = 60
    w, s, e, n = sheet_bounds_rt90("2D9h")
    cx, cy = transform((w + e) / 2, (s + n) / 2, RT90, SWEREF99TM)
    return np.clip(img, 1, 255).astype(np.uint8), Affine(1, 0, cx - 200, 0, -1, cy + 200)


def test_dark_disc_in_open_field_is_accepted() -> None:
    img, tr = _field_with("disc")
    candidates, _, _ = detect(img, tr, "2D9h", BaselineConfig(**OPEN))
    accepted = [c for c in candidates if c.accepted]
    assert len(accepted) == 1
    assert accepted[0].area_m2 == pytest.approx(np.pi * 10**2, rel=0.1)
    assert accepted[0].inside_sheet


def test_ditch_is_rejected_as_elongated() -> None:
    img, tr = _field_with("ditch")
    candidates, _, _ = detect(img, tr, "2D9h", BaselineConfig(**OPEN))
    assert candidates and not any(c.accepted for c in candidates)
    assert any("elongation" in c.reasons for c in candidates)


def test_config_rejects_unknown_keys() -> None:
    with pytest.raises(ValueError):
        BaselineConfig(**OPEN, extra_threshold=1.0)


def test_reject_reasons_names_every_failed_filter() -> None:
    feats = {
        "area_m2": 10,
        "solidity": 0.5,
        "circularity": 0.9,
        "elongation": 1.0,
        "contrast": 50,
        "texture": 1,
        "edge": 3,
        "surround_grey": 100,
        "surround_texture": 2,
    }
    assert reject_reasons(feats, BaselineConfig(**OPEN)) == ["small", "solidity", "surround_grey"]


@pytest.mark.parametrize(
    ("area", "expected"),
    [(500, "0-0.1 ha"), (1_000, "0.1-0.3 ha"), (25_000, "2-4 ha"), (600_000, ">50 ha")],
)
def test_size_class_uses_the_report_classes(area: float, expected: str) -> None:
    assert size_class(area) == expected


def test_local_std_is_zero_on_flat_image() -> None:
    assert np.allclose(local_std(np.full((20, 20), 7.0), 5), 0)
