import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from affine import Affine

from skanska_smavatten.sheets import SheetData, save_sheet
from skanska_smavatten.training import deadline, fold_sheets, resolve_device, train_run

CFG = {
    "seed": 1,
    "base_width": 4,
    "batch_size": 4,
    "learning_rate": 0.001,
    "weight_decay": 0.0001,
    "positive_share": 0.5,
    "jitter_px": 20,
}


def _sheet(code: str, seed: int) -> SheetData:
    rng = np.random.default_rng(seed)
    image = rng.integers(60, 200, (320, 320), dtype=np.uint8)
    points = rng.uniform(40, 280, (5, 2)).round()
    for r, c in points.astype(int):
        image[r - 3 : r + 4, c - 3 : c + 4] = 20  # a dark spot at each point
    return SheetData(code, image, np.ones((320, 320), bool), Affine.identity(), points, (0.0, 0.0), False)


def test_fold_sheets_holds_out_one_fold() -> None:
    folds = [["a", "b"], ["c"], ["d", "e"]]
    assert fold_sheets(folds, 2) == (["a", "b", "d", "e"], ["c"])
    assert fold_sheets(folds, None) == (["a", "b", "c", "d", "e"], [])
    with pytest.raises(ValueError):
        fold_sheets(folds, 4)


def test_repository_folds_cover_the_development_sheets_once() -> None:
    cfg = yaml.safe_load(Path("config/model_v2.yaml").read_text(encoding="utf-8"))
    folds = cfg["split"]["development_folds"]
    sheets = [s for fold in folds for s in fold]
    assert len(sheets) == len(set(sheets)) == 23
    assert not set(sheets) & set(cfg["split"]["test"]) and not set(sheets) & set(cfg["split"]["secondary_evaluation"])
    for k in range(1, 5):
        train, held = fold_sheets(folds, k)
        assert sorted(train + held) == sorted(sheets) and not set(train) & set(held)


def test_deadline_is_the_next_such_time() -> None:
    assert deadline("06:50", datetime(2026, 12, 17, 23, 0)) == datetime(2026, 12, 18, 6, 50)
    assert deadline("06:50", datetime(2026, 12, 18, 1, 0)) == datetime(2026, 12, 18, 6, 50)


def test_resolve_device() -> None:
    assert resolve_device("cpu").type == "cpu"
    with pytest.raises(ValueError):
        resolve_device("cuda")
    if not torch.backends.mps.is_available():
        with pytest.raises(ValueError):
            resolve_device("mps")


def test_stopped_run_resumes_to_the_same_model(tmp_path: Path) -> None:
    sheets = [_sheet("x", 0), _sheet("y", 1)]
    whole = train_run(sheets, CFG, torch.device("cpu"), tmp_path / "whole", 2, 8, log=lambda _: None)
    assert whole is not None
    stopped = train_run(sheets, CFG, torch.device("cpu"), tmp_path / "parts", 2, 8, until=datetime.now(), log=lambda _: None)
    assert stopped is None and (tmp_path / "parts" / "checkpoint.pt").exists()
    resumed = train_run(sheets, CFG, torch.device("cpu"), tmp_path / "parts", 2, 8, log=lambda _: None)
    assert resumed is not None and not (tmp_path / "parts" / "checkpoint.pt").exists()
    for a, b in zip(whole.state_dict().values(), resumed.state_dict().values(), strict=True):
        assert torch.equal(a, b)
    history = json.loads((tmp_path / "parts" / "history.json").read_text(encoding="utf-8"))
    assert [h["epoch"] for h in history] == [1, 2]


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is not available")
def test_train_run_on_mps(tmp_path: Path) -> None:
    model = train_run([_sheet("x", 0)], CFG, torch.device("mps"), tmp_path, 1, 8, log=lambda _: None)
    assert model is not None and next(model.parameters()).device.type == "mps"


def test_protocol2_fold_run_end_to_end(tmp_path: Path) -> None:
    prepared = tmp_path / "prepared"
    folds = [["s1", "s2"], ["s3"]]
    for i, code in enumerate(c for fold in folds for c in fold):
        save_sheet(_sheet(code, i), prepared / f"{code}.npz")
    cfg = {
        **CFG,
        "split": {"test": [], "secondary_evaluation": [], "development_folds": folds},
        "epochs": 30,
        "samples_per_epoch": 2048,
        "device": "cpu",
        "variants": {"A": {"bands": ["photo"]}, "B": {"bands": ["photo", "relief"]}},
    }
    config = tmp_path / "model_v2.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    command = [sys.executable, "pipeline/06_train.py", "--config", str(config), "--prepared", str(prepared)]
    command += ["--out", str(tmp_path / "out"), "--fold", "2", "--epochs", "1", "--samples-per-epoch", "8"]
    subprocess.run(command, check=True, capture_output=True)
    run_dir = tmp_path / "out" / "smoke" / "A" / "fold2"
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run["train_sheets"] == ["s1", "s2"] and run["held_out_sheets"] == ["s3"]
    assert run["smoke_test"] and run["device"] == "cpu" and run["epochs"] == 1
    heat = np.load(run_dir / "heat" / "s3.npz")["heat"]
    assert heat.shape == (320, 320) and np.isfinite(heat).all()
    variant_b = subprocess.run([*command[:-6], "--fold", "1", "--variant", "B"], capture_output=True, text=True)
    assert variant_b.returncode != 0 and "photo band" in variant_b.stderr


def test_protocol1_still_runs(tmp_path: Path) -> None:
    prepared = tmp_path / "prepared"
    for i, code in enumerate(["t1", "t2", "v1"]):
        save_sheet(_sheet(code, i), prepared / f"{code}.npz")
    cfg = {
        **CFG,
        "split": {"test": [], "validation": ["v1"], "train": ["t1", "t2"]},
        "epochs": 1,
        "samples_per_epoch": 8,
        "match_radius_m": 25,
        "thresholds": [0.1, 0.5],
    }
    config = tmp_path / "model.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out = tmp_path / "out"
    command = [sys.executable, "pipeline/06_train.py", "--config", str(config), "--prepared", str(prepared)]
    subprocess.run([*command, "--out", str(out)], check=True, capture_output=True)
    assert (out / "epoch_01.pt").exists()
    assert json.loads((out / "selection.json").read_text(encoding="utf-8"))["epoch"] == 1
