import csv
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from affine import Affine
from pydantic import ValidationError
from scipy.stats import spearmanr

from skanska_smavatten.crossval import (
    MatchCounts,
    SheetScore,
    ThresholdSummary,
    choose_threshold,
    forest_correlation,
    inside_mask,
    peaks_by_threshold,
    score_sheet,
    select_b,
    sheet_survival,
    summarise,
    surviving_mask,
)
from skanska_smavatten.model import find_peaks, render_heatmap
from skanska_smavatten.sheets import SheetData, save_sheet, world_to_pixels

OFFSET = (15.0, -44.0)
# Report points of every synthetic sheet as (row, col) pixels: the first lies outside the mask, the other four inside.
PIXELS = np.array([[55.0, 150.0], [20.0, 20.0], [20.0, 90.0], [90.0, 20.0], [90.0, 90.0]])
SIZE = 160


def _sheet(code: str, x0: float) -> tuple[SheetData, list[dict]]:
    """A 160 x 160 m sheet at 1 m per pixel, and its CSV rows for the 1940s and 2000s.

    Point 0 lies where the mask is False and has a 2000s point 10 m away. Point 1 has a 2000s
    point exactly 50 m away and survives; point 2 has one 51 m away and does not.
    """
    tr = Affine(1.0, 0.0, x0, 0.0, -1.0, 6_100_160.0)
    world = np.stack([x0 + PIXELS[:, 1] + 0.5, 6_100_160.0 - PIXELS[:, 0] - 0.5], axis=1)
    printed = world - np.array(OFFSET)
    later = [printed[0] + (0.0, 10.0), printed[1] + (30.0, 40.0), printed[2] + (0.0, 51.0)]
    mask = np.ones((SIZE, SIZE), dtype=bool)
    mask[:, 130:] = False
    points = world_to_pixels(printed + np.array(OFFSET), tr)
    data = SheetData(code, np.full((SIZE, SIZE), 100, np.uint8), mask, tr, points, OFFSET, False)
    rows_csv = [{"sheet": code, "epoch": "1940", "easting": e, "northing": n} for e, n in printed]
    rows_csv += [{"sheet": code, "epoch": "2000", "easting": e, "northing": n} for e, n in later]
    return data, rows_csv


def _write_points(rows: list[dict], path: Path) -> Path:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["sheet", "epoch", "easting", "northing"])
        writer.writeheader()
        writer.writerows(rows)
    return path


def _heat(strong: list[int], weak: list[int] | None = None, false_bump: bool = False) -> np.ndarray:
    """Peaks three pixels below report points: 0.8 at the strong ones, 0.35 at the weak ones.

    With false_bump, a peak of 0.3 is added where there is no report point.
    """
    heat = render_heatmap(PIXELS[strong] + np.array([3.0, 0.0]), (SIZE, SIZE)) * 0.8
    if weak:
        heat = np.maximum(heat, render_heatmap(PIXELS[weak] + np.array([3.0, 0.0]), (SIZE, SIZE)) * 0.35)
    if false_bump:
        heat = np.maximum(heat, render_heatmap(np.array([[55.0, 55.0]]), (SIZE, SIZE)) * 0.3)
    return heat


def _score(code: str, matched: int, vanished_matched: int | None = None, threshold: float = 0.5) -> SheetScore:
    """Ten detections and ten report points, five of them surviving; F1 is matched / 10."""
    vanished_matched = min(matched, 5) if vanished_matched is None else vanished_matched
    return SheetScore(
        sheet=code,
        threshold=threshold,
        detections=10,
        references=10,
        matched=matched,
        surviving=5,
        surviving_matched=matched - vanished_matched,
        vanished=5,
        vanished_matched=vanished_matched,
    )


def test_surviving_mask_includes_the_radius() -> None:
    p40 = np.array([[0.0, 0.0], [1000.0, 0.0], [2000.0, 0.0]])
    p00 = np.array([[30.0, 40.0], [1000.0, 51.0]])
    assert surviving_mask(p40, p00, 50).tolist() == [True, False, False]
    assert surviving_mask(p40, np.zeros((0, 2)), 50).tolist() == [False, False, False]


def test_sheet_survival_follows_the_prepared_points(tmp_path: Path) -> None:
    data, rows = _sheet("s1", 400_000.0)
    points_csv = _write_points(rows, tmp_path / "points.csv")
    assert sheet_survival(points_csv, data, 50).tolist() == [True, True, False, False, False]
    shuffled = rows[:5][::-1] + rows[5:]
    with pytest.raises(ValueError, match="line up"):
        sheet_survival(_write_points(shuffled, tmp_path / "shuffled.csv"), data, 50)


def test_inside_mask_rounds_and_clips() -> None:
    mask = np.zeros((10, 10), dtype=bool)
    mask[9, 9] = mask[2, 3] = True
    points = np.array([[12.0, 15.0], [2.4, 2.6], [2.6, 2.6]])
    assert inside_mask(points, mask).tolist() == [True, True, False]


def test_score_sheet_counts_matches_per_group(tmp_path: Path) -> None:
    data, rows = _sheet("s1", 400_000.0)
    surviving = sheet_survival(_write_points(rows, tmp_path / "points.csv"), data, 50)
    heat = _heat([0, 1, 2], false_bump=True).astype(np.float16)
    high, low = score_sheet(heat, data, surviving, [0.5, 0.2], 25, 15)
    # The peak at point 0 lies outside the mask; point 0 survives but is not a reference.
    assert (low.threshold, low.detections, low.references, low.matched) == (0.2, 3, 4, 2)
    assert (low.surviving, low.surviving_matched, low.vanished, low.vanished_matched) == (1, 1, 3, 1)
    assert low.recall_surviving == 1.0 and low.recall_vanished == pytest.approx(1 / 3)
    assert (high.threshold, high.detections, high.matched, high.f1) == (0.5, 2, 2, pytest.approx(2 / 3))
    with pytest.raises(ValueError, match="shape"):
        score_sheet(heat[:-1], data, surviving, [0.5], 25, 15)


def test_peaks_by_threshold_equals_find_peaks_at_each_threshold() -> None:
    rng = np.random.default_rng(1)
    centres = rng.uniform(0, 200, (60, 2))
    heat = (render_heatmap(centres, (200, 200), sigma=4) * rng.uniform(0.05, 1.0, (200, 200)) ** 0.1).astype(np.float16)
    heat[50:60, 50:60] = np.float16(0.5)  # a plateau of equal maxima
    mask = np.ones((200, 200), dtype=bool)
    mask[:, 170:] = False
    thresholds = [0.05, 0.1, 0.3, 0.5, 0.7, 0.9]
    peaks = peaks_by_threshold(heat, mask, thresholds, 15)
    for t in thresholds:
        np.testing.assert_array_equal(peaks[t], find_peaks(heat.astype(np.float32), mask, t, 15))
    assert len(peaks[0.05]) > len(peaks[0.5]) > 0


def test_score_sheet_needs_metre_pixels(tmp_path: Path) -> None:
    data, rows = _sheet("s1", 400_000.0)
    surviving = sheet_survival(_write_points(rows, tmp_path / "points.csv"), data, 50)
    coarse = SheetData("s1", data.image, data.mask, Affine(2.0, 0.0, 0.0, 0.0, -2.0, 0.0), data.points, OFFSET, False)
    with pytest.raises(ValueError, match="1 m"):
        score_sheet(_heat([1]), coarse, surviving, [0.5], 25, 15)


VALID = {
    "detections": 10,
    "references": 10,
    "matched": 4,
    "surviving": 5,
    "surviving_matched": 1,
    "vanished": 5,
    "vanished_matched": 3,
}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"vanished": 6}, "add up to references"),
        ({"vanished_matched": 1}, "add up to matched"),
        ({"surviving": 2, "vanished": 8, "surviving_matched": 3, "vanished_matched": 1}, "cannot exceed the group"),
        ({"detections": 3}, "cannot exceed detections"),
    ],
)
def test_counts_must_come_from_one_matching(changes: dict, message: str) -> None:
    assert MatchCounts(**VALID).f1 == pytest.approx(0.4)
    with pytest.raises(ValidationError, match=message):
        MatchCounts(**{**VALID, **changes})


def test_summary_is_macro_for_f1_and_micro_for_the_pooled_scores() -> None:
    perfect = SheetScore(
        sheet="a",
        threshold=0.5,
        detections=10,
        references=10,
        matched=10,
        surviving=2,
        surviving_matched=2,
        vanished=8,
        vanished_matched=8,
    )
    empty = SheetScore(
        sheet="b",
        threshold=0.5,
        detections=90,
        references=90,
        matched=0,
        surviving=10,
        surviving_matched=0,
        vanished=80,
        vanished_matched=0,
    )
    summary = summarise([perfect, empty])
    assert summary.macro_f1 == 0.5 and summary.sheets == 2
    assert (summary.precision, summary.recall, summary.f1) == pytest.approx((0.1, 0.1, 0.1))
    assert summary.recall_vanished == pytest.approx(8 / 88) and summary.recall_surviving == pytest.approx(2 / 12)
    with pytest.raises(ValueError, match="mix"):
        summarise([perfect, _score("c", 5, threshold=0.2)])
    with pytest.raises(ValueError, match="twice"):
        summarise([perfect, perfect])


def _summary(threshold: float, macro_f1: float) -> ThresholdSummary:
    zero = dict.fromkeys(("detections", "references", "matched", "surviving", "surviving_matched"), 0)
    return ThresholdSummary(threshold=threshold, sheets=1, macro_f1=macro_f1, vanished=0, vanished_matched=0, **zero)


def test_choose_threshold_takes_the_highest_macro_f1_and_the_lower_threshold_on_a_tie() -> None:
    summaries = [_summary(0.4, 0.5), _summary(0.1, 0.3), _summary(0.3, 0.5), _summary(0.2, 0.4)]
    assert choose_threshold(summaries).threshold == 0.3
    summaries.append(_summary(0.25, 0.5 - 1e-12))
    assert choose_threshold(summaries).threshold == 0.25
    assert choose_threshold([_summary(0.1, 0.3), _summary(0.2, 0.31)]).threshold == 0.2


SHEETS = [f"s{i:02d}" for i in range(23)]
RULE = {"min_macro_f1_gain": 0.02, "min_sheets_better": 13, "max_vanished_recall_drop": 0.02}


def test_b_is_selected_when_all_three_conditions_hold() -> None:
    a = [_score(code, 5) for code in SHEETS]
    b = [_score(code, 6 if i < 13 else 5) for i, code in enumerate(SHEETS)]
    selection = select_b(a, b, **RULE)
    assert selection.b_selected
    assert [c.holds for c in selection.conditions] == [True, True, True]
    assert selection.conditions[0].value == pytest.approx(13 * 0.1 / 23)
    assert selection.conditions[1].value == 13


@pytest.mark.parametrize(
    ("failing", "b_matched", "b_vanished"),
    [
        # Better on 13 sheets and worse on 10: the gain is 0.3 / 23, below 0.02.
        (0, [6] * 13 + [4] * 10, None),
        # Much better on 12 sheets only.
        (1, [9] * 12 + [5] * 11, None),
        # Better everywhere, by finding surviving points while missing vanished ones.
        (2, [6] * 23, [1] * 23),
    ],
)
def test_each_condition_alone_blocks_b(failing: int, b_matched: list[int], b_vanished: list[int] | None) -> None:
    a = [_score(code, 5, vanished_matched=3) for code in SHEETS]
    b = [
        _score(code, m, None if b_vanished is None else b_vanished[i])
        for i, (code, m) in enumerate(zip(SHEETS, b_matched, strict=True))
    ]
    selection = select_b(a, b, **RULE)
    assert [c.holds for c in selection.conditions] == [i != failing for i in range(3)]
    assert not selection.b_selected


def test_vanished_recall_drop_at_the_limit_holds() -> None:
    a = [_vanished_only("x", 50, 25), _vanished_only("y", 50, 25)]
    b = [_vanished_only("x", 50, 24), _vanished_only("y", 50, 24)]
    assert 0.5 - 0.48 > 0.02  # the drop of exactly 2 points is not exact in floating point
    selection = select_b(a, b, 0.0, 0, 0.02)
    assert selection.conditions[2].value == pytest.approx(0.02) and selection.conditions[2].holds


def _vanished_only(code: str, references: int, matched: int) -> SheetScore:
    return SheetScore(
        sheet=code,
        threshold=0.5,
        detections=references,
        references=references,
        matched=matched,
        surviving=0,
        surviving_matched=0,
        vanished=references,
        vanished_matched=matched,
    )


def test_vanished_recall_is_compared_pooled_over_the_sheets() -> None:
    a = [_vanished_only("x", 100, 50), _vanished_only("y", 10, 5)]
    b = [_vanished_only("x", 100, 46), _vanished_only("y", 10, 6)]
    # Averaged per sheet, B's recall on vanished points would rise from 0.5 to 0.53; pooled it drops by 3 / 110.
    selection = select_b(a, b, 0.0, 0, 0.02)
    assert selection.conditions[2].value == pytest.approx(3 / 110) and not selection.conditions[2].holds


def test_macro_f1_gain_at_the_limit_holds() -> None:
    selection = select_b([_vanished_only("x", 100, 50)], [_vanished_only("x", 100, 52)], 0.02, 0, 1.0)
    assert selection.conditions[0].value == pytest.approx(0.02) and selection.conditions[0].holds


def test_select_b_needs_the_same_sheets() -> None:
    with pytest.raises(ValueError, match="different sheets"):
        select_b([_score("x", 5)], [_score("y", 5)], **RULE)


def test_forest_correlation() -> None:
    f1 = {"a": 0.1, "b": 0.4, "c": 0.3}
    corr = forest_correlation(f1, {"a": 0.0, "b": 0.5, "c": 0.2, "other": 1.0})
    assert corr.rho == pytest.approx(1.0) and corr.sheets == 3
    assert forest_correlation({"a": 0.2, "b": 0.2}, {"a": 0.1, "b": 0.5}).rho is None
    with pytest.raises(ValueError, match="no forest share"):
        forest_correlation(f1, {"a": 0.0})


TRAINING = {"epochs": 30, "samples_per_epoch": 2048, "seed": 20261211}


def _tree(tmp_path: Path, variants: dict[str, dict[str, dict]], folds_done: tuple[int, ...] = (1, 2)) -> list[str]:
    """Writes prepared sheets, a points CSV, a configuration and fold outputs; returns the script's arguments.

    variants maps a variant to the keyword arguments of _heat for each sheet. A short test run
    with a heatmap of the wrong shape is written under smoke/, where it must not be read.
    """
    folds = [["s1", "s2"], ["s3"]]
    rows = []
    for i, code in enumerate(["s1", "s2", "s3"]):
        data, sheet_rows = _sheet(code, 400_000.0 + 1000 * i)
        save_sheet(data, tmp_path / "prepared" / f"{code}.npz")
        rows += sheet_rows
    _write_points(rows, tmp_path / "points.csv")
    cfg = {
        "split": {"test": [], "secondary_evaluation": [], "development_folds": folds},
        "match_radius_m": 25,
        "min_peak_distance_m": 15,
        "thresholds": [0.5, 0.2, 0.9],
        "variants": {"A": {"bands": ["photo"]}, "B": {"bands": ["photo", "relief"]}},
        "survival_radius_m": 50,
        "select_b_if": {"min_macro_f1_gain": 0.02, "min_sheets_better": 2, "max_vanished_recall_drop": 0.02},
        **TRAINING,
    }
    (tmp_path / "model_v2.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    model_dir = tmp_path / "model2"
    for name, hits in variants.items():
        for k in folds_done:
            fold_dir = model_dir / name / f"fold{k}"
            (fold_dir / "heat").mkdir(parents=True)
            for code in folds[k - 1]:
                heat = _heat(**hits[code]).astype(np.float16)
                np.savez_compressed(fold_dir / "heat" / f"{code}.npz", heat=heat)
            run = {"variant": name, "fold": str(k), "held_out_sheets": folds[k - 1], "smoke_test": False, **TRAINING}
            (fold_dir / "run.json").write_text(json.dumps({**run, "device": "cpu"}), encoding="utf-8")
    smoke = model_dir / "smoke" / "A" / "fold1"
    (smoke / "heat").mkdir(parents=True)
    np.savez_compressed(smoke / "heat" / "s1.npz", heat=np.zeros((5, 5), np.float16))
    smoke_run = {"fold": "1", "held_out_sheets": ["s1"], "smoke_test": True}
    (smoke / "run.json").write_text(json.dumps(smoke_run), encoding="utf-8")
    args = ["--config", str(tmp_path / "model_v2.yaml"), "--prepared", str(tmp_path / "prepared")]
    return [*args, "--points", str(tmp_path / "points.csv"), "--model-dir", str(model_dir)]


def _run(args: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    spec = importlib.util.spec_from_file_location("cross_validate", Path("pipeline/09_cross_validate.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(sys, "argv", ["09_cross_validate.py", *args])
    module.main()


# A finds two, four (weakly) and three of the four references inside the mask; B finds all four
# on every sheet and adds a false 0.3 peak. Per sheet, A's F1 ranks differently at 0.2 and 0.5.
A_HITS = {"s1": {"strong": [1, 2]}, "s2": {"strong": [], "weak": [1, 2, 3, 4]}, "s3": {"strong": [1, 2, 3]}}
B_HITS = dict.fromkeys(("s1", "s2", "s3"), {"strong": [1, 2, 3, 4], "false_bump": True})


def test_script_scores_both_variants_and_selects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = _tree(tmp_path, {"A": A_HITS, "B": B_HITS})
    forest = tmp_path / "forest.csv"
    shares = {"s1": 0.1, "s2": 0.9, "s3": 0.5}
    forest.write_text("sheet,forest_share\n" + "".join(f"{k},{v}\n" for k, v in shares.items()), encoding="utf-8")
    _run([*args, "--forest", str(forest)], monkeypatch)
    report = json.loads((tmp_path / "model2" / "crossval.json").read_text(encoding="utf-8"))
    a, b = report["variants"]["A"], report["variants"]["B"]
    assert report["thresholds"] == [0.2, 0.5, 0.9]
    # A's weak peaks on s2 count only at 0.2. B's false peak costs precision at 0.2.
    assert a["chosen_threshold"] == 0.2 and b["chosen_threshold"] == 0.5
    s1 = a["thresholds"]["0.2"]["sheets"]["s1"]
    assert (s1["detections"], s1["references"], s1["matched"]) == (2, 4, 2)
    assert (s1["surviving"], s1["surviving_matched"], s1["vanished"], s1["vanished_matched"]) == (1, 1, 3, 1)
    assert a["thresholds"]["0.2"]["summary"]["detections"] == 9 and a["thresholds"]["0.5"]["summary"]["detections"] == 5
    assert a["thresholds"]["0.2"]["summary"]["macro_f1"] == pytest.approx((2 / 3 + 1 + 6 / 7) / 3)
    assert b["thresholds"]["0.5"]["summary"]["macro_f1"] == 1.0
    assert [f["fold"] for f in a["folds"]] == ["1", "2"]
    f1_at = {t: [a["thresholds"][t]["sheets"][c]["f1"] for c in shares] for t in ("0.2", "0.5")}
    assert spearmanr(f1_at["0.2"], list(shares.values())).statistic == pytest.approx(1.0)
    assert spearmanr(f1_at["0.5"], list(shares.values())).statistic == pytest.approx(-0.5)
    assert a["forest_correlation"]["rho"] == pytest.approx(1.0) and a["forest_correlation"]["sheets"] == 3
    assert b["forest_correlation"]["rho"] is None  # B's F1 is 1 on every sheet
    assert report["forest"] == {"file": forest.as_posix(), "shares": shares}
    selection = report["selection"]
    assert selection["status"] == "applied" and (selection["threshold_a"], selection["threshold_b"]) == (0.2, 0.5)
    assert [c["value"] for c in selection["conditions"][1:2]] == [2]  # s2 is a tie and does not count for B
    assert [c["holds"] for c in selection["conditions"]] == [True, True, True] and selection["b_selected"]


def test_script_reports_a_alone_when_b_is_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(_tree(tmp_path, {"A": A_HITS}), monkeypatch)
    report = json.loads((tmp_path / "model2" / "crossval.json").read_text(encoding="utf-8"))
    assert "Forest correlation not computed" in capsys.readouterr().out and report["forest"] is None
    assert report["variants"]["A"]["status"] == "complete" and report["variants"]["A"]["forest_correlation"] is None
    assert report["variants"]["B"]["status"] == "absent"
    assert report["selection"] == {"status": "not applied", "reason": "variant B is absent"}


def test_script_stops_when_a_sheet_has_no_out_of_fold_heatmap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = _tree(tmp_path, {"A": A_HITS}, folds_done=(1,))
    with pytest.raises(SystemExit, match=r"leave \['s3'\] without an out-of-fold heatmap"):
        _run(args, monkeypatch)


def _edit_run(run_json: Path, **changes: object) -> None:
    run = json.loads(run_json.read_text(encoding="utf-8"))
    run_json.write_text(json.dumps({**run, **changes}), encoding="utf-8")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"smoke_test": True}, "short test run"),
        ({"epochs": 1}, "epochs is 1 in run.json and 30 in the configuration"),
        ({"samples_per_epoch": 64}, "samples_per_epoch is 64 in run.json and 2048"),
        ({"seed": 1}, "seed is 1 in run.json and 20261211"),
        ({"variant": "B"}, "run.json says variant B, the folder A"),
        ({"fold": "2"}, "says fold 2"),
        ({"held_out_sheets": ["s1"]}, r"held out \['s1'\]; the configuration's fold is \['s1', 's2'\]"),
    ],
)
def test_script_rejects_a_fold_that_does_not_match_the_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changes: dict, message: str
) -> None:
    args = _tree(tmp_path, {"A": A_HITS})
    _edit_run(tmp_path / "model2" / "A" / "fold1" / "run.json", **changes)
    with pytest.raises(SystemExit, match=message):
        _run(args, monkeypatch)


def test_script_scores_the_runs_of_another_seed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args, seed = _tree(tmp_path, {"A": A_HITS}), TRAINING["seed"] + 1
    folder = tmp_path / "model2" / "seeds" / str(seed)
    shutil.copytree(tmp_path / "model2" / "A", folder / "A")
    with pytest.raises(SystemExit, match=f"seed is {TRAINING['seed']} in run.json and {seed}"):
        _run([*args, "--seed", str(seed)], monkeypatch)
    for k in (1, 2):
        _edit_run(folder / "A" / f"fold{k}" / "run.json", seed=seed)
    _run([*args, "--seed", str(seed)], monkeypatch)
    report = json.loads((folder / "crossval.json").read_text(encoding="utf-8"))
    assert {fold["seed"] for fold in report["variants"]["A"]["folds"]} == {seed}
    assert not (tmp_path / "model2" / "crossval.json").exists()


def test_script_stops_when_a_heatmap_is_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = _tree(tmp_path, {"A": A_HITS})
    (tmp_path / "model2" / "A" / "fold1" / "heat" / "s2.npz").unlink()
    with pytest.raises(SystemExit, match=r"s2\.npz is missing"):
        _run(args, monkeypatch)


def test_script_needs_a_forest_share_for_every_development_sheet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = _tree(tmp_path, {"A": A_HITS})
    forest = tmp_path / "forest.csv"
    forest.write_text("sheet,forest_share\ns1,0.1\ns2,0.9\n", encoding="utf-8")
    with pytest.raises(SystemExit, match=r"no forest share for \['s3'\]"):
        _run([*args, "--forest", str(forest)], monkeypatch)
