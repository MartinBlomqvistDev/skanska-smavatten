from pathlib import Path

import pytest

from skanska_smavatten.sheets import split_sheets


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
