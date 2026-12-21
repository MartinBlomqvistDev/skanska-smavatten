import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from skanska_smavatten.visibility import (
    Candidate,
    allowed_random,
    cohen_kappa,
    crop_fits,
    disc_offsets,
    disc_share,
    draw,
    forest_class,
    random_pool,
    reading,
    render_crop,
    wilson_interval,
)


def _step(number: str, name: str):
    """A numbered pipeline script loaded as a module."""
    path = next(Path("pipeline").glob(f"{number}_*.py"))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_disc_offsets_hold_the_pixel_centres_within_the_radius() -> None:
    offsets = disc_offsets(2)
    assert len(offsets) == 13  # 1 + 4 at distance 1, 4 at sqrt(2), 4 at distance 2
    assert np.hypot(*offsets.T).max() == 2


def test_disc_share_counts_pixels_outside_the_raster_as_zero() -> None:
    forest = np.ones((5, 5), dtype=np.uint8)
    assert disc_share(forest, 2, 2, 2) == 1.0
    assert disc_share(forest, 0, 0, 2) == pytest.approx(6 / 13)  # the corner keeps 6 of the 13 pixels
    half = np.zeros((5, 5), dtype=np.uint8)
    half[:, 3:] = 1
    assert disc_share(half, 2, 2, 1) == pytest.approx(1 / 5)


def test_forest_class_limits() -> None:
    assert forest_class(0.0, 0.1, 0.75) == "open"
    assert forest_class(0.0999, 0.1, 0.75) == "open"
    assert forest_class(0.1, 0.1, 0.75) == "edge"
    assert forest_class(0.7499, 0.1, 0.75) == "edge"
    assert forest_class(0.75, 0.1, 0.75) == "woodland"
    with pytest.raises(ValueError):
        forest_class(0.5, 0.8, 0.75)


def test_crop_fits_needs_half_pixels_on_every_side() -> None:
    assert crop_fits(2, 2, 2, (5, 5))
    assert not crop_fits(1, 2, 2, (5, 5))
    assert not crop_fits(2, 3, 2, (5, 5))


def _distance(shape: tuple[int, int], point: tuple[float, float]) -> np.ndarray:
    rows, cols = np.indices(shape)
    return np.hypot(rows - point[0], cols - point[1])


def test_allowed_random_keeps_crops_inside_the_raster_and_the_mask() -> None:
    mask = np.ones((40, 40), dtype=bool)
    no_water = np.zeros((40, 40), dtype=np.uint8)
    rows, cols = np.nonzero(allowed_random(mask, np.zeros((0, 2)), no_water, 5, 3, 4))
    assert (rows.min(), rows.max(), cols.min(), cols.max()) == (4, 35, 4, 35)
    outside = mask.copy()
    outside[:, :20] = False
    allowed = allowed_random(outside, np.zeros((0, 2)), no_water, 5, 3, 4)
    assert not allowed[:, :20].any() and allowed[4:36, 20:36].all()


def test_allowed_random_measures_from_the_exact_position_of_every_point() -> None:
    mask = np.zeros((60, 60), dtype=bool)
    mask[2:50, 10:50] = True
    no_water = np.zeros((60, 60), dtype=np.uint8)
    points = [
        (30.49, 30.49),  # fractional, inside the mask
        (30.0, 5.0),  # inside the raster, outside the mask, within reach of mask pixels
        (-3.0, 45.0),  # outside the raster, within reach of mask pixels
    ]
    allowed = allowed_random(mask, np.array(points), no_water, 8, 3, 0)
    for point in points:
        distance = _distance(mask.shape, point)
        assert not allowed[distance < 8].any()
        assert allowed[mask & (distance >= 8) & (distance < 9)].any()
    # rounding the fractional point to (30, 30) would allow pixels such as (38, 30), 7.51 from (30.49, 30.49)
    assert not allowed[38, 30]


def test_allowed_random_keeps_away_from_water() -> None:
    mask = np.ones((40, 40), dtype=bool)
    water = np.zeros((40, 40), dtype=np.uint8)
    water[10, 30] = 1
    allowed = allowed_random(mask, np.zeros((0, 2)), water, 5, 3, 4)
    distance = _distance(mask.shape, (10, 30))
    assert not allowed[distance <= 3].any()
    assert allowed[(distance > 3) & (distance < 5)].all()


def test_random_pool_draws_distinct_allowed_pixels_at_random() -> None:
    allowed = np.zeros((40, 40), dtype=bool)
    allowed[5:25, 10:30] = True
    pool = random_pool(allowed, 60, np.random.default_rng(3))
    assert pool.shape == (60, 2)
    assert allowed[pool[:, 0], pool[:, 1]].all()
    assert len({tuple(p) for p in pool}) == 60
    assert (pool == random_pool(allowed, 60, np.random.default_rng(3))).all()
    other = random_pool(allowed, 60, np.random.default_rng(4))
    assert {tuple(p) for p in pool} != {tuple(p) for p in other}
    # the draw spreads over the whole area, not only its first rows
    assert pool[:, 0].min() < 10 and pool[:, 0].max() > 20 and pool[:, 1].min() < 15 and pool[:, 1].max() > 25
    with pytest.raises(ValueError, match="allowed pixels"):
        random_pool(allowed, 401, np.random.default_rng(3))


def test_draw_is_random_and_does_not_depend_on_the_order_of_the_candidates() -> None:
    pool = [Candidate("2D0f", r, c, "missed", 0.0) for r in range(5) for c in range(4)]
    first = draw(pool, 6, np.random.default_rng(7))
    assert first == draw(list(reversed(pool)), 6, np.random.default_rng(7))
    assert len(set(first)) == 6
    draws = {tuple(draw(pool, 6, np.random.default_rng(seed))) for seed in range(5)}
    assert len(draws) == 5
    assert tuple(sorted(pool, key=lambda c: (c.row, c.col))[:6]) not in draws
    assert draw(pool, 0, np.random.default_rng(7)) == []
    with pytest.raises(ValueError):
        draw(pool, 21, np.random.default_rng(7))


def test_render_crop_shows_the_photo_plain_and_ringed() -> None:
    image = (np.arange(400, dtype=np.uint16).reshape(20, 20) % 200).astype(np.uint8)
    rgb = render_crop(image, 10, 10, 4, 3, 2)
    side = 9 * 3
    assert rgb.shape == (side, 2 * side + 3, 3)
    plain = rgb[:, :side]
    expected = np.repeat(np.repeat(image[6:15, 6:15], 3, axis=0), 3, axis=1)
    assert (plain == expected[:, :, None]).all()
    assert (rgb[:, side : side + 3] == 255).all()
    marked = rgb[:, side + 3 :]
    red = (marked == (255, 40, 40)).all(axis=2)
    assert red.any()
    centre = side // 2
    assert not red[centre, centre]
    assert red[centre, centre + 6]  # 2 pixels of the photo, 3 screen pixels each
    assert (marked[~red] == plain[~red]).all()
    with pytest.raises(ValueError, match="does not fit"):
        render_crop(image, 2, 10, 4, 3, 2)


def test_cohen_kappa() -> None:
    labels = ("visible", "possible", "not visible")
    assert cohen_kappa(["visible", "possible"], ["visible", "possible"], labels) == 1.0
    a = ["visible"] * 5 + ["not visible"] * 5
    b = ["visible"] * 4 + ["not visible"] * 6
    # observed 0.9; expected 0.5 * 0.4 + 0.5 * 0.6 = 0.5
    assert cohen_kappa(a, b, labels) == pytest.approx(0.8)
    assert cohen_kappa(["visible"] * 3, ["visible"] * 3, labels) is None
    with pytest.raises(ValueError):
        cohen_kappa(["visible"], [], labels)
    with pytest.raises(ValueError, match="outside"):
        cohen_kappa(["seen"], ["visible"], labels)


def test_wilson_interval() -> None:
    low, high = wilson_interval(8, 10)
    assert low == pytest.approx(0.4902, abs=1e-4)
    assert high == pytest.approx(0.9433, abs=1e-4)
    assert wilson_interval(0, 5)[0] == 0.0
    assert wilson_interval(5, 5)[1] == 1.0
    with pytest.raises(ValueError):
        wilson_interval(3, 0)


def test_reading_follows_the_share_and_is_firm_only_inside_its_band() -> None:
    assert reading(0.55, 0.80, 0.68, 0.5, 0.25) == ("photograph", True)
    assert reading(0.40, 0.70, 0.55, 0.5, 0.25) == ("photograph", False)
    assert reading(0.30, 0.45, 0.37, 0.5, 0.25) == ("both", True)
    assert reading(0.20, 0.45, 0.32, 0.5, 0.25) == ("both", False)
    assert reading(0.05, 0.20, 0.10, 0.5, 0.25) == ("other source", True)
    assert reading(0.10, 0.30, 0.18, 0.5, 0.25) == ("other source", False)
    with pytest.raises(ValueError):
        reading(0.1, 0.2, 0.15, 0.25, 0.5)


def test_firm_readings_at_fifty_points() -> None:
    def firm(k: int) -> tuple[str, bool]:
        low, high = wilson_interval(k, 50)
        return reading(low, high, k / 50, 0.5, 0.25)

    assert [k for k in range(51) if firm(k) == ("photograph", True)][0] == 32
    assert [k for k in range(51) if firm(k) == ("other source", True)][-1] == 6
    assert not any(firm(k) == ("both", True) for k in range(51))


# Step 16 on a small sample: 4 missed, 5 found and 5 random points, rated in batches of 5.
GROUPS_14 = ["missed"] * 4 + ["found"] * 5 + ["random"] * 5
CLASSES_14 = ["open", "open", "open", "woodland"] + ["open"] * 4 + ["woodland"] + ["open"] * 4 + ["woodland"]
IN_RING_14 = ["1", "0", "0", "0"] + ["1"] * 5 + ["0"] * 5
RULES = """
rating_batch: 5
valid_if: {min_found_visible: 0.8, max_random_visible: 0.2}
in_class: {min_found_visible: 0.5, max_random_visible: 0.2}
reading: {photograph_from: 0.5, other_source_below: 0.25}
"""
SECOND = ["v001", "v005", "v010"]


def _summary(
    tmp_path: Path, monkeypatch, claude_rows: list[str], second_rows: list[str] | None = None, rules: str = RULES
) -> dict:
    with (tmp_path / "key.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(
            ["id", "sheet", "row", "col", "easting", "northing", "group", "forest_share", "forest_class"]
            + ["nearest_detection_m", "detection_in_ring"]
        )
        for k, (g, f, ring) in enumerate(zip(GROUPS_14, CLASSES_14, IN_RING_14, strict=True)):
            writer.writerow([f"v{k + 1:03d}", "2D0f", 7, 9, 1007.5, 2092.5, g, 0.0, f, "12.00", ring])
    (tmp_path / "sample.json").write_text(json.dumps({"second_rater": SECOND}), encoding="utf-8")
    (tmp_path / "claude.csv").write_text("id,visibility,setting\n" + "".join(claude_rows), encoding="utf-8")
    if second_rows is None:
        second_rows = ["v001,visible,open field\n", "v005,possible,farmyard\n", "v010,not visible,open field\n"]
    (tmp_path / "second.csv").write_text("id,visibility,setting\n" + "".join(second_rows), encoding="utf-8")
    (tmp_path / "visibility.yaml").write_text(rules, encoding="utf-8")
    _plan_for(tmp_path / "second.csv", tmp_path / "plan.json")
    argv = ["17", "--config", str(tmp_path / "visibility.yaml"), "--key-dir", str(tmp_path)]
    argv += ["--claude", str(tmp_path / "claude.csv"), "--second", str(tmp_path / "second.csv")]
    monkeypatch.setattr(sys, "argv", [*argv, "--plan", str(tmp_path / "plan.json")])
    _step("17", "visibility_summary").main()
    return json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))


def _plan_for(second: Path, plan: Path) -> None:
    """A rating plan whose entries record the second rater's file as it is now."""
    digest = hashlib.sha256(second.read_bytes()).hexdigest()
    plan.write_text(json.dumps([{"batch": "01", "attempt": 1, "second_rater_sha256": digest}]), encoding="utf-8")


def _rows(levels: dict[int, str], settings: dict[int, str] | None = None, skip: tuple[int, ...] = ()) -> list[str]:
    settings = settings or {}
    return [
        f"v{k:03d},{levels.get(k, 'not visible')},{settings.get(k, 'open field')}\n" for k in range(1, 15) if k not in skip
    ]


def _visible(*ids: int) -> dict[int, str]:
    return dict.fromkeys(ids, "visible")


def test_summary_counts_groups_classes_settings_and_batches(tmp_path, monkeypatch) -> None:
    levels = _visible(1, 2, 5, 6, 7, 8, 9) | {3: "possible"}
    summary = _summary(tmp_path, monkeypatch, _rows(levels, {2: "farmyard"}))
    missed = summary["by_group"]["missed"]
    assert (missed["n"], missed["visible"], missed["possible"], missed["not visible"]) == (4, 2, 1, 1)
    assert summary["by_group_and_forest"]["missed"]["open"]["visible"] == 2
    assert summary["by_group_and_forest"]["missed"]["woodland"]["not visible"] == 1
    assert summary["by_group_and_setting"]["missed"]["farmyard"]["visible"] == 1
    assert summary["missed_by_forest_and_setting"]["open"]["open field"]["n"] == 2
    assert summary["missed_without_detection_in_ring"]["open"]["n"] == 2  # v001 has a detection in its ring
    assert summary["by_batch"]["01"]["missed"]["n"] == 4 and summary["by_batch"]["01"]["found"]["n"] == 1
    assert summary["by_batch"]["03"]["random"]["n"] == 4
    assert summary["valid"]["holds"] is True  # found 5 of 5, random 0 of 5
    open_class = summary["readings"]["open"]
    assert open_class["reading"] == "photograph" and open_class["firm"] is False and open_class["used"] is True
    woodland = summary["readings"]["woodland"]
    assert woodland["reading"] == "other source" and woodland["passes_own_controls"] is True
    assert summary["unrated"] == [] and summary["unrated_batches"] == []


def test_summary_validity_bar_needs_both_controls(tmp_path, monkeypatch) -> None:
    summary = _summary(tmp_path, monkeypatch, _rows(_visible(5, 6, 7, 8, 10, 11)))
    assert summary["valid"]["found_visible"] == 0.8 and summary["valid"]["random_visible"] == 0.4
    assert summary["valid"]["holds"] is False
    assert not any(r["used"] for r in summary["readings"].values())
    summary = _summary(tmp_path, monkeypatch, _rows(_visible(5, 6, 7, 10)))
    assert summary["valid"]["found_visible"] == 0.6 and summary["valid"]["holds"] is False


def test_summary_class_needs_its_own_controls(tmp_path, monkeypatch) -> None:
    # pooled: found 4 of 5 and random 1 of 5 pass; woodland's own random point (v014) is visible
    summary = _summary(tmp_path, monkeypatch, _rows(_visible(1, 4, 5, 6, 7, 9, 14)))
    assert summary["valid"]["holds"] is True
    assert summary["readings"]["open"]["used"] is True
    woodland = summary["readings"]["woodland"]
    assert woodland["random_visible"] == 1.0 and woodland["passes_own_controls"] is False and woodland["used"] is False
    assert woodland["reading"] is None and woodland["missed_visible"] == 1.0
    # woodland's own found point (v009) is not visible
    summary = _summary(tmp_path, monkeypatch, _rows(_visible(1, 4, 5, 6, 7, 8)))
    assert summary["valid"]["holds"] is True
    assert summary["readings"]["woodland"]["found_visible"] == 0.0 and summary["readings"]["woodland"]["used"] is False


def test_summary_reads_a_class_only_when_the_pooled_bar_holds(tmp_path, monkeypatch) -> None:
    # found 3 of 5 fails the pooled bar; open's own controls pass (found 3 of 4, random 0 of 4)
    summary = _summary(tmp_path, monkeypatch, _rows(_visible(1, 2, 5, 6, 7)))
    assert summary["valid"]["holds"] is False
    open_class = summary["readings"]["open"]
    assert open_class["passes_own_controls"] is True
    assert open_class["used"] is False and open_class["reading"] is None
    assert open_class["missed_visible"] == pytest.approx(2 / 3)  # still reported


def test_summary_class_limits_are_inclusive(tmp_path, monkeypatch) -> None:
    # open: found 2 of 4 = 0.5 and random 0 of 4; woodland: found 1 of 1, random 0 of 1
    summary = _summary(tmp_path, monkeypatch, _rows(_visible(5, 6, 9)))
    assert summary["readings"]["open"]["found_visible"] == 0.5
    assert summary["readings"]["open"]["passes_own_controls"] is True


def test_summary_class_random_ceiling(tmp_path, monkeypatch) -> None:
    rules = RULES.replace(
        "in_class: {min_found_visible: 0.5, max_random_visible: 0.2}",
        "in_class: {min_found_visible: 0.5, max_random_visible: 0.25}",
    )
    # open random 1 of 4 = 0.25: passes at a ceiling of 0.25, fails at 0.20
    summary = _summary(tmp_path, monkeypatch, _rows(_visible(5, 6, 7, 8, 9, 10)), rules=rules)
    assert summary["readings"]["open"]["random_visible"] == 0.25
    assert summary["readings"]["open"]["passes_own_controls"] is True
    summary = _summary(tmp_path, monkeypatch, _rows(_visible(5, 6, 7, 8, 9, 10)))
    assert summary["readings"]["open"]["passes_own_controls"] is False


def test_summary_reports_agreement_on_every_measure(tmp_path, monkeypatch) -> None:
    summary = _summary(tmp_path, monkeypatch, _rows(_visible(1, 5, 6, 7, 8) | {10: "possible"}))
    agreement = summary["agreement"]
    # Claude: v001 visible, v005 visible, v010 possible; second rater: visible, possible, not visible
    assert agreement["visibility"]["n"] == 3
    assert agreement["visibility"]["equal_share"] == pytest.approx(1 / 3)
    # three levels: observed 1/3; expected 2/3 * 1/3 + 1/3 * 1/3 = 1/3, so kappa is 0
    assert agreement["visibility"]["kappa"] == pytest.approx(0.0)
    # visible or not: Claude V, V, N against V, N, N; observed 2/3, expected 2/9 + 2/9 = 4/9
    assert agreement["visible_or_not"]["equal_share"] == pytest.approx(2 / 3)
    assert agreement["visible_or_not"]["kappa"] == pytest.approx(0.4)
    assert agreement["setting"]["equal_share"] == pytest.approx(2 / 3)


def test_summary_leaves_out_a_whole_unrated_batch(tmp_path, monkeypatch) -> None:
    summary = _summary(tmp_path, monkeypatch, _rows(_visible(1, 5), skip=(11, 12, 13, 14)))
    assert summary["unrated"] == ["v011", "v012", "v013", "v014"] and summary["unrated_batches"] == ["03"]
    assert summary["by_group"]["random"]["n"] == 1 and summary["by_group"]["random"]["unrated"] == 4
    summary = _summary(tmp_path, monkeypatch, _rows(_visible(1, 5), skip=tuple(range(6, 15))))
    assert summary["unrated_batches"] == ["02", "03"]
    assert summary["by_group"]["random"]["n"] == 0 and summary["valid"]["random_visible"] is None
    assert summary["valid"]["holds"] is False
    assert summary["readings"]["open"]["passes_own_controls"] is False
    assert summary["agreement"]["visibility"]["n"] == 2


def test_summary_writes_the_key_without_positions(tmp_path, monkeypatch) -> None:
    _summary(tmp_path, monkeypatch, _rows(_visible(1)))
    with (tmp_path / "key_public.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 14 and rows[0]["id"] == "v001"
    assert not {"row", "col", "easting", "northing"} & set(rows[0])
    assert rows[0]["detection_in_ring"] == "1" and rows[0]["group"] == "missed"


def test_summary_refuses_bad_or_incomplete_ratings(tmp_path, monkeypatch) -> None:
    claude = _rows(_visible(1))
    with pytest.raises(SystemExit, match="seen"):
        _summary(tmp_path, monkeypatch, [*claude[:-1], "v014,seen,open field\n"])
    with pytest.raises(SystemExit, match="twice"):
        _summary(tmp_path, monkeypatch, [*claude, "v014,visible,open field\n"])
    with pytest.raises(SystemExit, match="not in the sample"):
        _summary(tmp_path, monkeypatch, [*claude, "v099,visible,open field\n"])
    with pytest.raises(SystemExit, match="partly rated"):
        _summary(tmp_path, monkeypatch, _rows(_visible(1), skip=(3,)))
    with pytest.raises(SystemExit, match="missing"):
        _summary(tmp_path, monkeypatch, claude, ["v001,visible,open field\n"])
    _summary(tmp_path, monkeypatch, claude)
    second = tmp_path / "second.csv"
    second.write_text(second.read_text(encoding="utf-8").replace("possible", "visible"), encoding="utf-8")
    argv = ["17", "--config", str(tmp_path / "visibility.yaml"), "--key-dir", str(tmp_path), "--claude"]
    argv += [str(tmp_path / "claude.csv"), "--second", str(second), "--plan", str(tmp_path / "plan.json")]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):  # changed after the plan recorded it
        _step("17", "visibility_summary").main()
    second.unlink()
    with pytest.raises(SystemExit):
        _step("17", "visibility_summary").main()
