"""Tests for the comparison of training seeds."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

from skanska_smavatten.crossval import SheetScore, summarise

SEEDS = (1, 2, 3)
SHEETS = ["s1", "s2"]


def _score(sheet: str, threshold: float, matched: int) -> SheetScore:
    """Ten detections and ten vanished points, so that F1 is matched / 10."""
    counts = {"detections": 10, "references": 10, "matched": matched, "surviving": 0, "surviving_matched": 0}
    return SheetScore(sheet=sheet, threshold=threshold, **counts, vanished=10, vanished_matched=matched)


def _tree(tmp_path: Path, matched: dict[int, dict[float, tuple[int, int]]], chosen: dict[int, float]) -> list[str]:
    """Writes the two configurations and each seed's crossval.json; returns the script's arguments."""
    rule = {"min_macro_f1_gain": 0.02, "min_sheets_better": 2, "max_vanished_recall_drop": 0.02}
    protocol = {"seed": SEEDS[0], "split": {"development_folds": [["s1"], ["s2"]]}, "select_b_if": rule}
    (tmp_path / "model_v2.yaml").write_text(yaml.safe_dump(protocol), encoding="utf-8")
    rules = {"protocol_config": str(tmp_path / "model_v2.yaml"), "variant": "A", "seeds": list(SEEDS[1:])}
    (tmp_path / "seed_spread.yaml").write_text(yaml.safe_dump(rules), encoding="utf-8")
    for seed, per_threshold in matched.items():
        thresholds = {}
        for t, hits in per_threshold.items():
            scores = [_score(code, t, n) for code, n in zip(SHEETS, hits, strict=True)]
            sheets = {s.sheet: s.model_dump(exclude={"sheet", "threshold"}) for s in scores}
            thresholds[str(t)] = {"summary": summarise(scores).model_dump(exclude={"threshold"}), "sheets": sheets}
        folds = [{"fold": str(k), "seed": seed} for k in (1, 2)]
        result = {"status": "complete", "folds": folds, "chosen_threshold": chosen[seed], "thresholds": thresholds}
        folder = tmp_path / "model2" / ("" if seed == SEEDS[0] else f"seeds/{seed}")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "crossval.json").write_text(json.dumps({"variants": {"A": result}}), encoding="utf-8")
    return ["--config", str(tmp_path / "seed_spread.yaml"), "--model-dir", str(tmp_path / "model2")]


def _run(args: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    spec = importlib.util.spec_from_file_location("seed_spread", Path("pipeline/19_seed_spread.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(sys, "argv", ["19_seed_spread.py", *args])
    module.main()


MATCHED = {1: {0.1: (2, 2), 0.2: (4, 4)}, 2: {0.1: (6, 5), 0.2: (3, 3)}, 3: {0.1: (1, 1), 0.2: (5, 4)}}
CHOSEN = {1: 0.2, 2: 0.1, 3: 0.2}


def test_spread_and_selections_between_seeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _run(_tree(tmp_path, MATCHED, CHOSEN), monkeypatch)
    report = json.loads((tmp_path / "model2" / "seed_spread.json").read_text(encoding="utf-8"))
    own, fixed = report["own_threshold"], report["fixed_threshold"]
    assert own["per_seed"] == pytest.approx({"1": 0.40, "2": 0.55, "3": 0.45})
    assert own["largest_difference"] == pytest.approx(0.15) and own["mean"] == pytest.approx(1.4 / 3)
    assert own["sd"] == pytest.approx(0.0763763, abs=1e-6)
    assert fixed["threshold"] == 0.2 and fixed["per_seed"] == pytest.approx({"1": 0.40, "2": 0.30, "3": 0.45})
    # Seed 2 beats seeds 1 and 3 on both sheets. Seed 3 beats seed 1 on one sheet, which is too few.
    selection = report["selection_between_seeds"]
    assert report["next_margin"] == own["largest_difference"]
    assert len(selection["pairs"]) == 6 and selection["selected"] == 2
    assert {(p["from"], p["to"]) for p in selection["pairs"] if p["selected"]} == {(1, 2), (3, 2)}


def test_the_next_margin_is_never_below_protocol_2s(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _run(_tree(tmp_path, {seed: {0.2: (4, 4)} for seed in SEEDS}, dict.fromkeys(SEEDS, 0.2)), monkeypatch)
    report = json.loads((tmp_path / "model2" / "seed_spread.json").read_text(encoding="utf-8"))
    assert report["own_threshold"]["largest_difference"] == 0 and report["next_margin"] == 0.02
    assert report["selection_between_seeds"]["selected"] == 0


def test_stops_on_a_missing_seed_another_seed_or_other_sheets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = _tree(tmp_path, MATCHED, CHOSEN)
    path = tmp_path / "model2" / "seeds" / "3" / "crossval.json"
    original = path.read_text(encoding="utf-8")
    report = json.loads(original)
    report["variants"]["A"]["folds"][1]["seed"] = 2
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(SystemExit, match="not complete with seed 3"):
        _run(args, monkeypatch)
    report = json.loads(original)
    del report["variants"]["A"]["thresholds"]["0.1"]["sheets"]["s2"]
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(SystemExit, match="do not cover the 2 development sheets"):
        _run(args, monkeypatch)
    path.unlink()
    with pytest.raises(SystemExit, match="is missing"):
        _run(args, monkeypatch)
    assert not (tmp_path / "model2" / "seed_spread.json").exists()
