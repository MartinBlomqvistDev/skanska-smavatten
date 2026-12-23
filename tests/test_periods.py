import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from affine import Affine

from skanska_smavatten.periods import Photographs
from skanska_smavatten.sheets import SheetData, save_sheet

OFFSETS = {"1940": [17.3, -47.5], "1980": [10.9, -30.1], "2000": [10.5, -31.7]}
SETTINGS = {
    "photographs": {"2000": {"first_year": 1998}, "1980": {"first_year": 1985, "missing_squares": ["1C"]}},
    "print_offset_m": OFFSETS,
}
FOLDS = [["1C8h", "2D0f"], ["1C8j", "3D4b"]]
CODES = [code for fold in FOLDS for code in fold]


def _sheet(code: str, seed: int, offset: list[float]) -> SheetData:
    rng = np.random.default_rng(seed)
    image = rng.integers(60, 200, (320, 320), dtype=np.uint8)
    points = rng.uniform(40, 280, (5, 2)).round()
    return SheetData(code, image, np.ones((320, 320), bool), Affine(1, 0, 0, 0, -1, 0), points, tuple(offset), False)


def _photographs(root: Path) -> Photographs:
    """Writes every photograph of the four sheets and the logs of the later ones."""
    photographs = Photographs(root / "prepared", root / "later", SETTINGS)
    for k, (period, offset) in enumerate(OFFSETS.items()):
        codes = photographs.sheets(period, CODES)
        for i, code in enumerate(codes):
            save_sheet(_sheet(code, 10 * k + i, offset), photographs.path(period, code))
        if period != "1940":
            log = {"sheets": {code: {"faults": []} for code in codes}}
            (root / "later" / f"{period}.json").write_text(json.dumps(log), encoding="utf-8")
    return photographs


def test_sheets_leaves_out_the_squares_without_a_photograph(tmp_path: Path) -> None:
    photographs = Photographs(tmp_path, tmp_path, SETTINGS)
    assert photographs.sheets("1940", CODES) == photographs.sheets("2000", CODES) == CODES
    assert photographs.sheets("1980", CODES) == ["2D0f", "3D4b"]


def test_load_reads_the_photograph_of_the_period(tmp_path: Path) -> None:
    photographs = _photographs(tmp_path)
    images = [photographs.load(period, "2D0f").image for period in OFFSETS]
    assert not np.array_equal(images[0], images[1]) and not np.array_equal(images[1], images[2])


def test_load_refuses_a_missing_unchecked_or_misplaced_photograph(tmp_path: Path) -> None:
    photographs = _photographs(tmp_path)
    with pytest.raises(SystemExit, match="is missing"):
        photographs.load("1980", "1C8h")
    photographs.path("1940", "1C8h").replace(photographs.path("1940", "2D0f"))
    with pytest.raises(SystemExit, match="holds sheet 1C8h"):
        photographs.load("1940", "2D0f")
    photographs.path("1980", "3D4b").replace(photographs.path("2000", "3D4b"))
    with pytest.raises(SystemExit, match="not those of the 2000s"):
        photographs.load("2000", "3D4b")
    log = {"sheets": {"2D0f": {"faults": ["coverage"]}}}
    (tmp_path / "later" / "2000.json").write_text(json.dumps(log), encoding="utf-8")
    for code in ("2D0f", "1C8j"):
        with pytest.raises(SystemExit, match="has not passed the checks"):
            photographs.load("2000", code)


def _fold_command(root: Path) -> list[str]:
    """A short run that holds out fold 2 of the four sheets."""
    _photographs(root)
    base = yaml.safe_load(Path("config/model_v2.yaml").read_text(encoding="utf-8"))
    base |= {"split": {"development_folds": FOLDS}, "base_width": 4, "batch_size": 4, "device": "cpu"}
    cfg = yaml.safe_load(Path("config/model_v3.yaml").read_text(encoding="utf-8"))
    cfg |= {"base_config": str(root / "base.yaml"), "later_photos_config": str(root / "later.yaml")}
    for name, content in (("base", base), ("later", SETTINGS), ("v3", cfg)):
        (root / f"{name}.yaml").write_text(yaml.safe_dump(content), encoding="utf-8")
    paths = ["--config", root / "v3.yaml", "--prepared", root / "prepared", "--later", root / "later", "--out", root / "out"]
    short = ["--fold", "2", "--epochs", "1", "--samples-per-epoch", "8"]
    return [sys.executable, "pipeline/22_train_periods.py", *map(str, paths), *short]


def test_fold_run_holds_out_every_photograph_of_a_sheet(tmp_path: Path) -> None:
    subprocess.run([*_fold_command(tmp_path), "--seed", "20261212"], check=True, capture_output=True)
    run_dir = tmp_path / "out" / "smoke" / "C" / "20261212" / "fold2"
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run["train_sheets"] == FOLDS[0] and run["held_out_sheets"] == FOLDS[1]
    assert run["train_photographs"] == {"1940": FOLDS[0], "1980": ["2D0f"], "2000": FOLDS[0]}
    assert run["held_out_photographs"] == {"1940": FOLDS[1], "1980": ["3D4b"], "2000": FOLDS[1]}
    assert run["smoke_test"] and run["seed"] == 20261212 and run["model"] == "C"
    assert sorted(p.relative_to(run_dir / "heat").as_posix() for p in run_dir.glob("heat/*/*.npz")) == [
        "1940/1C8j.npz",
        "1940/3D4b.npz",
        "1980/3D4b.npz",
        "2000/1C8j.npz",
        "2000/3D4b.npz",
    ]
    heat = np.load(run_dir / "heat" / "2000" / "3D4b.npz")["heat"]
    assert heat.shape == (320, 320) and np.isfinite(heat).all()


def test_fold_run_refuses_a_seed_outside_the_protocol(tmp_path: Path) -> None:
    result = subprocess.run([*_fold_command(tmp_path), "--seed", "1"], capture_output=True, text=True)
    assert result.returncode == 2 and "--seed must be one of" in result.stderr


def test_repository_periods_cover_the_protocols_sheets() -> None:
    cfg = yaml.safe_load(Path("config/model_v3.yaml").read_text(encoding="utf-8"))
    later = yaml.safe_load(Path(cfg["later_photos_config"]).read_text(encoding="utf-8"))
    folds = yaml.safe_load(Path(cfg["base_config"]).read_text(encoding="utf-8"))["split"]["development_folds"]
    photographs = Photographs(Path("data/prepared"), Path("data/later_photos"), later)
    codes = [code for fold in folds for code in fold]
    counts = {period: len(photographs.sheets(period, codes)) for period in cfg["models"]["C"]["periods"]}
    assert counts == {"1940": 23, "1980": 12, "2000": 23}
