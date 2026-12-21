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

from skanska_smavatten.model import CHIP
from skanska_smavatten.relief import ReliefData, save_relief
from skanska_smavatten.sheets import SheetData, save_sheet
from skanska_smavatten.training import ChipSampler, deadline, fold_sheets, resolve_device, train_run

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
    return SheetData(code, image, np.ones((320, 320), bool), Affine(1, 0, 0, 0, -1, 0), points, (0.0, 0.0), False)


def test_sampler_turns_the_relief_band_with_the_photo() -> None:
    s = _sheet("x", 0)
    band = s.image.astype(np.float32) * 0.01  # the relief band is the photo, scaled
    sampler = ChipSampler([s], 0.5, 20, np.random.default_rng(3), [(band, np.ones(s.image.shape, bool))])
    for _ in range(8):
        x, heat, mask = sampler.sample()
        assert x.shape == (2, CHIP, CHIP) and heat.shape == mask.shape == (CHIP, CHIP)
        slope, intercept = np.polyfit(x[1].ravel(), x[0].ravel(), 1)  # the photo got contrast and brightness only
        assert np.allclose(x[0], slope * x[1] + intercept, atol=1e-4) and 0.8 <= slope < 1.25
    photo_only = ChipSampler([s], 0.5, 20, np.random.default_rng(3)).sample()[0]
    assert photo_only.shape == (1, CHIP, CHIP)
    with pytest.raises(ValueError, match="one band and one mask per sheet"):
        ChipSampler([s], 0.5, 20, np.random.default_rng(3), [(band[:-1], np.ones(s.image.shape, bool))])


def test_sampler_leaves_the_relief_band_unscaled() -> None:
    s = _sheet("x", 0)
    band = np.random.default_rng(1).normal(0, 1, s.image.shape).astype(np.float32)
    valid = np.ones(s.image.shape, bool)
    x = ChipSampler([s], 0.0, 20, np.random.default_rng(4), [(band, valid)]).sample()[0]
    assert abs(float(x[1].mean())) < 1e-4 and float(x[1].std()) == pytest.approx(1.0, abs=2e-3)  # std + 1e-3 in normalise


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


def _fold_command(tmp_path: Path) -> list[str]:
    """Writes three sheets in two folds and a configuration; returns a short run that holds out fold 2."""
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
    return [*command, "--out", str(tmp_path / "out"), "--fold", "2", "--epochs", "1", "--samples-per-epoch", "8"]


def test_protocol2_fold_run_end_to_end(tmp_path: Path) -> None:
    subprocess.run(_fold_command(tmp_path), check=True, capture_output=True)
    run_dir = tmp_path / "out" / "smoke" / "A" / "fold2"
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run["train_sheets"] == ["s1", "s2"] and run["held_out_sheets"] == ["s3"]
    assert run["smoke_test"] and run["device"] == "cpu" and run["epochs"] == 1
    heat = np.load(run_dir / "heat" / "s3.npz")["heat"]
    assert heat.shape == (320, 320) and np.isfinite(heat).all()
    assert run["bands"] == ["photo"] and run["seed"] == CFG["seed"]


def test_another_seed_trains_another_model_in_its_own_folder(tmp_path: Path) -> None:
    command, seed = _fold_command(tmp_path), CFG["seed"] + 1
    subprocess.run(command, check=True, capture_output=True)
    subprocess.run([*command, "--seed", str(seed)], check=True, capture_output=True)
    own, other = (tmp_path / "out" / part / "smoke" / "A" / "fold2" for part in ("", f"seeds/{seed}"))
    assert json.loads((other / "run.json").read_text(encoding="utf-8"))["seed"] == seed
    heats = [np.load(folder / "heat" / "s3.npz")["heat"] for folder in (own, other)]
    assert not np.array_equal(*heats)


@pytest.mark.parametrize(
    ("extra", "message"),
    [(["--seed", str(CFG["seed"])], "the configuration's own seed"), (["--seed", "1", "--variant", "B"], "for variant A")],
)
def test_seed_option_refuses_the_own_seed_and_variant_b(tmp_path: Path, extra: list[str], message: str) -> None:
    done = subprocess.run([*_fold_command(tmp_path), *extra], capture_output=True, text=True)
    assert done.returncode == 2 and message in done.stderr
    assert not (tmp_path / "out").exists()


def _variant_b_setup(tmp_path: Path) -> list[str]:
    prepared, relief = tmp_path / "prepared", tmp_path / "relief"
    folds = [["s1", "s2"], ["s3"]]
    for i, code in enumerate(c for fold in folds for c in fold):
        s = _sheet(code, i)
        save_sheet(s, prepared / f"{code}.npz")
        band = np.where(s.image < 50, -1.0, 0.0).astype(np.float32)  # the dark spots lie in hollows
        save_relief(ReliefData(code, band, np.ones(s.image.shape, bool), s.transform, 25.0, ("t",)), relief / f"{code}.npz")
    cfg = {
        **CFG,
        "split": {"test": [], "secondary_evaluation": [], "development_folds": folds},
        "epochs": 30,
        "samples_per_epoch": 2048,
        "device": "cpu",
        "variants": {"A": {"bands": ["photo"]}, "B": {"bands": ["photo", "relief"]}},
        "relief": {"smoothing_sigma_m": 25},
    }
    config = tmp_path / "model_v2.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    command = [sys.executable, "pipeline/06_train.py", "--config", str(config), "--prepared", str(prepared)]
    command += ["--relief", str(relief), "--out", str(tmp_path / "out"), "--variant", "B", "--fold", "2"]
    return [*command, "--epochs", "1", "--samples-per-epoch", "8"]


def _gating(tmp_path: Path, passed: bool) -> None:
    (tmp_path / "out").mkdir(exist_ok=True)
    result = {"auc": 0.7 if passed else 0.55, "passed": passed}
    (tmp_path / "out" / "gating_check.json").write_text(json.dumps(result), encoding="utf-8")


def test_variant_b_waits_for_a_passed_gating_check(tmp_path: Path) -> None:
    command = _variant_b_setup(tmp_path)
    missing = subprocess.run(command, capture_output=True, text=True)
    assert missing.returncode != 0 and "only after pipeline/11_gating_check.py passes" in missing.stderr
    _gating(tmp_path, passed=False)
    failed = subprocess.run(command, capture_output=True, text=True)
    assert failed.returncode != 0 and "did not pass (AUC 0.55)" in failed.stderr
    (tmp_path / "out" / "gating_check.json").write_text(json.dumps({"auc": 0.55, "passed": "false"}), encoding="utf-8")
    not_boolean = subprocess.run(command, capture_output=True, text=True)
    assert not_boolean.returncode != 0 and "did not pass (AUC 0.55)" in not_boolean.stderr
    assert not (tmp_path / "out" / "smoke" / "B").exists()


def test_variant_b_trains_on_both_bands(tmp_path: Path) -> None:
    command = _variant_b_setup(tmp_path)
    _gating(tmp_path, passed=True)
    subprocess.run(command, check=True, capture_output=True)
    run_dir = tmp_path / "out" / "smoke" / "B" / "fold2"
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run["variant"] == "B" and run["bands"] == ["photo", "relief"] and run["held_out_sheets"] == ["s3"]
    first = torch.load(run_dir / "model.pt")["down.0.0.weight"]
    assert first.shape[1] == 2
    heat = np.load(run_dir / "heat" / "s3.npz")["heat"]
    assert heat.shape == (320, 320) and np.isfinite(heat).all()


def test_variant_b_refuses_a_relief_band_on_another_grid(tmp_path: Path) -> None:
    command = _variant_b_setup(tmp_path)
    _gating(tmp_path, passed=True)
    s = _sheet("s1", 0)
    shifted = Affine.translation(1.0, 0.0)
    band = np.zeros(s.image.shape, np.float32)
    save_relief(ReliefData("s1", band, np.ones(s.image.shape, bool), shifted, 25.0, ("t",)), tmp_path / "relief" / "s1.npz")
    wrong_grid = subprocess.run(command, capture_output=True, text=True)
    assert wrong_grid.returncode != 0 and "does not lie on the grid" in wrong_grid.stderr
    save_relief(
        ReliefData("s1", band, np.ones(s.image.shape, bool), s.transform, 10.0, ("t",)), tmp_path / "relief" / "s1.npz"
    )
    wrong_sigma = subprocess.run(command, capture_output=True, text=True)
    assert wrong_sigma.returncode != 0 and "smoothed with sigma 10.0 m" in wrong_sigma.stderr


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
    refused = subprocess.run([*command, "--out", str(tmp_path / "other"), "--seed", "1"], capture_output=True, text=True)
    assert refused.returncode == 2 and "for protocol 2" in refused.stderr and not (tmp_path / "other").exists()
