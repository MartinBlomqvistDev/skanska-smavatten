import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from affine import Affine

from skanska_smavatten.baseline import BaselineConfig
from skanska_smavatten.heldout import (
    SheetResult,
    baseline_detections,
    detections_on_sheet,
    report_counts,
    selected_model2,
    summarise_method,
)
from skanska_smavatten.model import UNet, render_heatmap
from skanska_smavatten.sheets import SheetData, save_sheet, world_to_pixels

OFFSET = (15.0, -44.0)
SIZE = 320
# Report points as (row, col): the first lies outside the mask. Point 1 survives, points 2 to 4 vanish.
PIXELS = np.array([[55.0, 300.0], [40.0, 40.0], [40.0, 200.0], [200.0, 40.0], [200.0, 200.0]])
BASELINE = {
    "background_sigma_m": 30,
    "dark_k": 4.0,
    "texture_window_m": 5,
    "min_area_m2": 25,
    "max_area_m2": 500000,
    "min_solidity": 0.75,
    "min_circularity": 0.3,
    "max_elongation": 4.0,
    "min_contrast": 0.0,
    "max_texture": 99.0,
    "min_edge": 0.0,
    "min_surround_grey": 180.0,
    "max_surround_texture": 8.0,
}
TRAINING = {"epochs": 30, "samples_per_epoch": 2048, "seed": 20261211}
FOLDS = [["d1", "d2"], ["d3"]]


def _transform(x0: float) -> Affine:
    return Affine(1.0, 0.0, x0, 0.0, -1.0, 6_100_000.0 + SIZE)


def _world(pixels: np.ndarray, tr: Affine) -> np.ndarray:
    """Pixel (row, col) centres as easting, northing."""
    east, north = tr @ (pixels[:, 1] + 0.5, pixels[:, 0] + 0.5)
    return np.stack([np.asarray(east), np.asarray(north)], axis=1)


def _sheet(code: str, x0: float, measured: bool = False) -> tuple[SheetData, list[dict]]:
    """A 320 x 320 m sheet whose mask leaves out the columns from 280, and its CSV rows for the 1940s and 2000s."""
    tr = _transform(x0)
    printed = _world(PIXELS, tr) - np.array(OFFSET)
    later = [printed[0] + (0.0, 10.0), printed[1] + (30.0, 40.0), printed[2] + (0.0, 51.0)]
    mask = np.ones((SIZE, SIZE), dtype=bool)
    mask[:, 280:] = False
    image = np.random.default_rng(len(code)).integers(60, 200, (SIZE, SIZE), dtype=np.uint8)
    points = world_to_pixels(printed + np.array(OFFSET), tr)
    data = SheetData(code, image, mask, tr, points, OFFSET, measured)
    rows = [{"sheet": code, "epoch": "1940", "easting": e, "northing": n} for e, n in printed]
    rows += [{"sheet": code, "epoch": "2000", "easting": e, "northing": n} for e, n in later]
    return data, rows


def _heat(peaks: dict[int, float], false_bump: bool = False) -> np.ndarray:
    """Peaks three pixels below the given report points, each with its height."""
    heat = np.zeros((SIZE, SIZE), np.float32)
    for i, height in peaks.items():
        heat = np.maximum(heat, render_heatmap(PIXELS[[i]] + np.array([3.0, 0.0]), (SIZE, SIZE)) * height)
    if false_bump:
        heat = np.maximum(heat, render_heatmap(np.array([[120.0, 120.0]]), (SIZE, SIZE)) * 0.3)
    return heat.astype(np.float16)


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _baseline(candidates: Path, data: SheetData, accepted_px: list[tuple[float, float]]) -> None:
    """Writes summary.json and candidates.csv with the given accepted pixels and one rejected candidate."""
    rows = []
    for px, accepted in [*((p, True) for p in accepted_px), ((float(PIXELS[3, 0]), float(PIXELS[3, 1])), False)]:
        east, north = _world(np.array([px]), data.transform)[0]
        rows.append({"id": len(rows), "easting": east, "northing": north, "accepted": str(accepted)})
    _write_csv(candidates / data.sheet / "candidates.csv", rows)
    summary = {"sheet": data.sheet, "config": BASELINE, "accepted": len(accepted_px)}
    (candidates / data.sheet / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


def _tree(tmp_path: Path, selection: dict | None = None, measured: bool = False) -> list[str]:
    """Writes every input of the step for test sheets t1 and t2 and former test sheet f1; returns its arguments.

    The heatmaps of both models on the test sheets are written beforehand, so the step reads
    them; model 2's heatmap of f1 is missing, so the step predicts it.
    """
    rows, sheets = [], {}
    for i, code in enumerate(["t1", "t2", "f1"]):
        data, sheet_rows = _sheet(code, 400_000.0 + 1000 * i, measured=measured and code == "t1")
        save_sheet(data, tmp_path / "prepared" / f"{code}.npz")
        rows += sheet_rows
        sheets[code] = data
    _write_csv(tmp_path / "points.csv", rows)
    _write_csv(
        tmp_path / "a3.csv", [{"sheet": c, "epoch": e, "count": 8, "area_m2": 1} for c in sheets for e in ("1940", "2000")]
    )
    cfg = {
        "split": {"test": ["t1", "t2"], "secondary_evaluation": ["f1"], "development_folds": FOLDS},
        "base_width": 4,
        "match_radius_m": 25,
        "min_peak_distance_m": 15,
        "survival_radius_m": 50,
        "variants": {"A": {"bands": ["photo"]}, "B": {"bands": ["photo", "relief"]}},
        "model1": {"epoch": 27, "threshold": 0.15},
        **TRAINING,
    }
    (tmp_path / "model_v2.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (tmp_path / "baseline.yaml").write_text(yaml.safe_dump(BASELINE), encoding="utf-8")

    model_dir = tmp_path / "model2"
    model_dir.mkdir()
    crossval = {
        "match_radius_m": 25,
        "min_peak_distance_m": 15,
        "survival_radius_m": 50,
        "variants": {
            "A": {"status": "complete", "chosen_threshold": 0.2},
            "B": {"status": "complete", "chosen_threshold": 0.3},
        },
        "selection": selection or {"status": "applied", "b_selected": False},
    }
    (model_dir / "crossval.json").write_text(json.dumps(crossval), encoding="utf-8")
    final = model_dir / "A" / "final"
    final.mkdir(parents=True)
    torch.manual_seed(0)
    torch.save(UNet(4).state_dict(), final / "model.pt")
    run = {"variant": "A", "bands": ["photo"], "fold": "final", "train_sheets": ["d3", "d1", "d2"], "smoke_test": False}
    (final / "run.json").write_text(json.dumps({**run, **TRAINING, "device": "cpu"}), encoding="utf-8")
    model1 = tmp_path / "model"
    model1.mkdir()
    torch.save(UNet(4).state_dict(), model1 / "epoch_27.pt")
    (model1 / "selection.json").write_text(json.dumps({"epoch": 27, "threshold": 0.15}), encoding="utf-8")

    heat = model_dir / "test" / "heat"
    # Model 2 at 0.2: on t1 the 0.17 peak at point 3 is too low; on t2 a false bump comes with all four.
    for method, code, peaks in [
        ("model2", "t1", _heat({1: 0.8, 2: 0.8, 3: 0.17})),
        ("model2", "t2", _heat({1: 0.8, 2: 0.8, 3: 0.8, 4: 0.8}, false_bump=True)),
        ("model1", "t1", _heat({3: 0.17})),
        ("model1", "t2", _heat({})),
    ]:
        (heat / method).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(heat / method / f"{code}.npz", heat=peaks)
    # The baseline finds point 4 on t1, 5 m off, and a candidate outside the mask that is left out.
    _baseline(tmp_path / "candidates", sheets["t1"], [(200.0, 205.0), (100.0, 300.0)])
    _baseline(tmp_path / "candidates", sheets["t2"], [])

    args = ["--config", tmp_path / "model_v2.yaml", "--prepared", tmp_path / "prepared", "--points", tmp_path / "points.csv"]
    args += ["--table", tmp_path / "a3.csv", "--model-dir", model_dir, "--model1-dir", model1]
    args += ["--candidates", tmp_path / "candidates", "--baseline-config", tmp_path / "baseline.yaml"]
    return [str(a) for a in args]


def _run(args: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    spec = importlib.util.spec_from_file_location("test_step", Path("pipeline/13_test.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(sys, "argv", ["13_test.py", *args])
    module.main()


def test_step_scores_all_three_methods_and_the_secondary_evaluation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _run(_tree(tmp_path), monkeypatch)
    report = json.loads((tmp_path / "model2" / "test" / "test.json").read_text(encoding="utf-8"))
    assert report["methods"]["model2"]["variant"] == "A" and report["methods"]["model2"]["threshold"] == 0.2
    assert report["methods"]["model1"]["threshold"] == 0.15 and report["prediction"]["device"] == "cpu"
    test = report["test"]["methods"]
    t1 = test["model2"]["sheets"]["t1"]
    assert (t1["detections"], t1["references"], t1["matched"], t1["report_count"]) == (2, 4, 2, 8)
    assert (t1["surviving"], t1["surviving_matched"], t1["vanished"], t1["vanished_matched"]) == (1, 1, 3, 1)
    assert t1["count_error_pct"] == -75.0 and t1["f1"] == pytest.approx(2 / 3)
    assert test["model2"]["sheets"]["t2"]["detections"] == 5 and test["model2"]["sheets"]["t2"]["matched"] == 4
    summary = test["model2"]["summary"]
    assert summary["macro_f1"] == pytest.approx((2 / 3 + 8 / 9) / 2)
    assert (summary["detections"], summary["references"], summary["matched"]) == (7, 8, 6)
    assert summary["precision"] == pytest.approx(6 / 7) and summary["report_count"] == 16
    # Model 1 at its own threshold of 0.15 finds the 0.17 peak that model 2 at 0.2 does not.
    m1 = test["model1"]["sheets"]
    assert (m1["t1"]["detections"], m1["t1"]["matched"], m1["t1"]["vanished_matched"]) == (1, 1, 1)
    assert m1["t2"]["detections"] == 0 and test["model1"]["summary"]["macro_f1"] == pytest.approx(0.2)
    b = test["baseline"]["sheets"]
    assert (b["t1"]["detections"], b["t1"]["matched"]) == (1, 1) and b["t2"]["detections"] == 0
    secondary = report["secondary_evaluation"]
    assert secondary["sheets"] == ["f1"] and list(secondary["methods"]) == ["model2"]
    assert secondary["methods"]["model2"]["sheets"]["f1"]["references"] == 4
    assert report["prediction"]["heatmaps_predicted"] == ["heat/model2/f1.npz"]
    assert len(report["prediction"]["heatmaps_read"]) == 4
    heat = np.load(tmp_path / "model2" / "test" / "heat" / "model2" / "f1.npz")["heat"]
    assert heat.dtype == np.float16 and heat.shape == (SIZE, SIZE)


def test_step_runs_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    args = _tree(tmp_path)
    _run(args, monkeypatch)
    written = (tmp_path / "model2" / "test" / "test.json").read_text(encoding="utf-8")
    (tmp_path / "model2" / "test" / "heat" / "model2" / "t1.npz").unlink()
    _run(args, monkeypatch)
    assert "evaluated once" in capsys.readouterr().out
    assert (tmp_path / "model2" / "test" / "test.json").read_text(encoding="utf-8") == written
    assert not (tmp_path / "model2" / "test" / "heat" / "model2" / "t1.npz").exists()


def _edit(path: Path, **changes: object) -> None:
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), **changes}), encoding="utf-8")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"smoke_test": True}, "short test run"),
        ({"fold": "1"}, "fold 1; expected A, final"),
        ({"bands": ["photo", "relief"]}, "used bands"),
        ({"seed": 1}, "seed is 1 in run.json"),
        ({"train_sheets": ["d1", "d2"]}, "not on the 23 development sheets"),
    ],
)
def test_step_rejects_a_final_model_that_does_not_match_the_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changes: dict, message: str
) -> None:
    args = _tree(tmp_path)
    _edit(tmp_path / "model2" / "A" / "final" / "run.json", **changes)
    with pytest.raises(SystemExit, match=message):
        _run(args, monkeypatch)


def test_step_waits_for_the_final_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = _tree(tmp_path)
    (tmp_path / "model2" / "A" / "final" / "model.pt").unlink()
    with pytest.raises(SystemExit, match="no finished final model"):
        _run(args, monkeypatch)


def test_step_does_not_read_the_relief_band(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = _tree(tmp_path, selection={"status": "applied", "b_selected": True})
    with pytest.raises(SystemExit, match="reads bands"):
        _run(args, monkeypatch)


def test_step_needs_model_1_as_protocol_1_selected_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = _tree(tmp_path)
    _edit(tmp_path / "model" / "selection.json", epoch=26)
    with pytest.raises(SystemExit, match="selected epoch 26"):
        _run(args, monkeypatch)


def test_step_keeps_the_frozen_offset_on_test_sheets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit, match="t1 was prepared with a measured offset"):
        _run(_tree(tmp_path, measured=True), monkeypatch)


def test_step_needs_the_baseline_as_configured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = _tree(tmp_path)
    (tmp_path / "baseline.yaml").write_text(yaml.safe_dump({**BASELINE, "dark_k": 3.0}), encoding="utf-8")
    with pytest.raises(ValueError, match="other parameters"):
        _run(args, monkeypatch)


def test_step_checks_the_matching_rules_of_the_cross_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = _tree(tmp_path)
    _edit(tmp_path / "model2" / "crossval.json", match_radius_m=30)
    with pytest.raises(SystemExit, match="scored with match_radius_m 30"):
        _run(args, monkeypatch)


@pytest.mark.parametrize(
    ("crossval", "expected"),
    [
        ({"selection": {"status": "applied", "b_selected": True}}, ("B", 0.3)),
        ({"selection": {"status": "applied", "b_selected": False}}, ("A", 0.2)),
        ({"selection": {"status": "not applied"}}, ("A", 0.2)),
    ],
)
def test_selected_model2(crossval: dict, expected: tuple[str, float]) -> None:
    variants = {"A": {"status": "complete", "chosen_threshold": 0.2}, "B": {"status": "complete", "chosen_threshold": 0.3}}
    assert selected_model2({**crossval, "variants": variants}) == expected


def test_selected_model2_needs_a_complete_a_without_a_selection() -> None:
    with pytest.raises(ValueError, match="not applied"):
        selected_model2({"selection": {"status": "not applied"}, "variants": {"A": {"status": "absent"}}})


def _result(sheet: str, detections: int, matched: int) -> SheetResult:
    counts = {"surviving": 2, "surviving_matched": min(matched, 2), "vanished": 8, "vanished_matched": max(matched - 2, 0)}
    return SheetResult(sheet=sheet, report_count=12, detections=detections, references=10, matched=matched, **counts)


def test_summary_is_macro_for_f1_and_pooled_for_the_counts() -> None:
    a, b = _result("a", 10, 10), _result("b", 30, 0)
    summary = summarise_method([a, b])
    assert summary.macro_f1 == pytest.approx(0.5) and summary.f1 == pytest.approx(2 * 0.25 * 0.5 / 0.75)
    assert (summary.detections, summary.references, summary.report_count) == (40, 20, 24)
    assert summary.count_error_pct == pytest.approx(100 * 16 / 24) and a.count_error_pct == pytest.approx(-100 / 6)
    with pytest.raises(ValueError, match="twice"):
        summarise_method([a, a])
    with pytest.raises(ValueError, match="no sheet results"):
        summarise_method([])


def test_report_counts_reads_one_epoch(tmp_path: Path) -> None:
    rows = [
        {"sheet": "a", "epoch": "1940", "count": 5, "area_m2": 1},
        {"sheet": "a", "epoch": "2000", "count": 3, "area_m2": 1},
    ]
    _write_csv(tmp_path / "a3.csv", rows)
    assert report_counts(tmp_path / "a3.csv") == {"a": 5} and report_counts(tmp_path / "a3.csv", "2000") == {"a": 3}


def test_detections_on_sheet_keeps_those_inside_the_mask() -> None:
    data, _ = _sheet("t1", 400_000.0)
    world = _world(np.array([[10.0, 20.0], [10.0, 290.0]]), data.transform)
    assert detections_on_sheet(world, data).tolist() == [[10.0, 20.0]]
    assert detections_on_sheet(np.zeros((0, 2)), data).shape == (0, 2)


def test_baseline_detections_check_the_count(tmp_path: Path) -> None:
    data, _ = _sheet("t1", 400_000.0)
    _baseline(tmp_path, data, [(20.0, 20.0)])
    assert baseline_detections(tmp_path, "t1", BaselineConfig(**BASELINE)).shape == (1, 2)
    _edit(tmp_path / "t1" / "summary.json", accepted=2)
    with pytest.raises(ValueError, match="counts 2 accepted candidates"):
        baseline_detections(tmp_path, "t1", BaselineConfig(**BASELINE))
