from pathlib import Path

import numpy as np
import pytest
from affine import Affine

from skanska_smavatten.sheets import SheetData, load_sheet, save_sheet, split_sheets, world_to_pixels


def _config(tmp_path: Path) -> Path:
    path = tmp_path / "model.yaml"
    path.write_text("split:\n  test: [2D9h]\n  validation: [2C2i, 2C8i]\n  train: [1C8h, 2C2i]\n", encoding="utf-8")
    return path


def test_split_sheets_keeps_order_and_drops_repeats(tmp_path: Path) -> None:
    assert split_sheets(_config(tmp_path), ("train", "validation")) == ["1C8h", "2C2i", "2C8i"]


def test_split_sheets_rejects_unknown_role(tmp_path: Path) -> None:
    with pytest.raises(KeyError):
        split_sheets(_config(tmp_path), ("holdout",))


def test_split_sheets_reads_the_repository_config() -> None:
    sheets = split_sheets(Path("config/model.yaml"), ("train", "validation", "test"))
    assert len(sheets) == 26


def test_split_sheets_reads_folds_and_every_role(tmp_path: Path) -> None:
    path = tmp_path / "model_v2.yaml"
    path.write_text("split:\n  test: [1D8h]\n  development_folds:\n    - [2C2i, 2C8i]\n    - [1C8h]\n", encoding="utf-8")
    assert split_sheets(path, ("development_folds",)) == ["2C2i", "2C8i", "1C8h"]
    assert split_sheets(path) == ["1D8h", "2C2i", "2C8i", "1C8h"]


def test_split_sheets_reads_both_repository_configs() -> None:
    assert len(split_sheets(Path("config/model.yaml"))) == 26
    assert len(split_sheets(Path("config/model_v2.yaml"))) == 30


def test_world_to_pixels_puts_pixel_centres_on_integers() -> None:
    tr = Affine(1.0, 0.0, 400_000.0, 0.0, -1.0, 6_100_000.0)
    world = np.array([[400_005.5, 6_099_996.5], [400_000.0, 6_100_000.0], [400_002.0, 6_099_990.0]])
    assert world_to_pixels(world, tr).tolist() == [[3.0, 5.0], [-0.5, -0.5], [9.5, 1.5]]
    assert world_to_pixels(np.zeros((0, 2)), tr).shape == (0, 2)


def test_load_sheet_needs_metre_pixels(tmp_path: Path) -> None:
    for name, pixel_m in (("fine", 1.0), ("coarse", 2.0)):
        tr = Affine(pixel_m, 0.0, 400_000.0, 0.0, -pixel_m, 6_100_000.0)
        data = SheetData(name, np.ones((4, 5), np.uint8), np.ones((4, 5), bool), tr, np.zeros((0, 2)), (0.0, 0.0), False)
        save_sheet(data, tmp_path / f"{name}.npz")
    assert load_sheet(tmp_path / "fine.npz").image.shape == (4, 5)
    with pytest.raises(ValueError, match="coarse is not on a north-up 1 m grid"):
        load_sheet(tmp_path / "coarse.npz")
