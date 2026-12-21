import csv
import hashlib
import importlib.util
import json
import sqlite3
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import shapely
import yaml
from affine import Affine

from skanska_smavatten.model import find_peaks, match_pairs
from skanska_smavatten.sheets import SheetData, save_sheet
from skanska_smavatten.visibility import FOREST_CLASSES, Candidate, disc_share, draw, forest_class, random_pool


def _step(number: str, name: str):
    """A numbered pipeline script loaded as a module."""
    path = next(Path("pipeline").glob(f"{number}_*.py"))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _blob(geometry: shapely.Geometry) -> bytes:
    """A GeoPackage geometry blob without an envelope."""
    return b"GP" + bytes([0, 0b00000001]) + struct.pack("<i", 3006) + shapely.to_wkb(geometry)


def _mark_layer(path: Path, features: list[tuple[shapely.Geometry, int]]) -> Path:
    """The tables of a mark layer that mark_polygons reads."""
    with sqlite3.connect(path) as con:
        con.execute("CREATE TABLE mark (fid INTEGER PRIMARY KEY, geom BLOB, objekttypnr INTEGER)")
        con.execute("CREATE VIRTUAL TABLE rtree_mark_geom USING rtree(id, minx, maxx, miny, maxy)")
        for fid, (geometry, kind) in enumerate(features, start=1):
            con.execute("INSERT INTO mark VALUES (?, ?, ?)", (fid, _blob(geometry), kind))
            west, south, east, north = shapely.bounds(geometry)
            con.execute("INSERT INTO rtree_mark_geom VALUES (?, ?, ?, ?, ?)", (fid, west, east, south, north))
    return path


def test_sheet_candidates_match_as_the_cross_validation_does() -> None:
    step = _step("15", "visibility_sample")
    mask = np.zeros((300, 300), dtype=bool)
    mask[50:250, 50:250] = True
    points = np.array([[100.4, 100.0], [100.0, 200.0], [199.6, 150.0], [20.0, 20.0]])
    tr = Affine(1.0, 0.0, 1000.0, 0.0, -1.0, 2300.0)
    data = SheetData("s1", np.zeros((300, 300), np.uint8), mask, tr, points, (0.0, 0.0), False)
    detections = np.array([[110.0, 100.0], [100.0, 240.0], [60.0, 60.0]])  # hits the first point only
    forest = np.zeros((300, 300), dtype=np.uint8)
    forest[:, 150:] = 1
    rules = {"crop_half_m": 40, "forest_radius_m": 10}
    protocol = {"match_radius_m": 25}
    published = {"detections": 3, "references": 3, "matched": 1}
    found, distances = step.sheet_candidates(data, detections, forest, rules, protocol, published)
    assert [(c.row, c.col, c.group) for c in found] == [(100, 100, "found"), (100, 200, "missed"), (200, 150, "missed")]
    assert found[0].forest_share == 0.0 and found[1].forest_share == 1.0
    assert found[2].forest_share == disc_share(forest, 200, 150, 10)  # at the rounded pixel, with the configured radius
    assert 0.4 < found[2].forest_share < 0.6
    assert distances[(100, 100)] == pytest.approx(9.6)  # from the exact position (100.4, 100), not its pixel
    assert distances[(100, 200)] == 40.0
    with pytest.raises(SystemExit, match="crossval.json"):
        step.sheet_candidates(data, detections, forest, rules, protocol, published | {"matched": 2})
    with pytest.raises(SystemExit, match="does not fit"):
        step.sheet_candidates(data, detections, forest, rules | {"crop_half_m": 120}, protocol, published)


def test_allowed_on_keeps_away_from_every_report_point_of_the_sheet() -> None:
    step = _step("15", "visibility_sample")
    mask = np.zeros((300, 300), dtype=bool)
    mask[50:250, 50:250] = True
    points = np.array([[40.0, 150.0], [150.5, 150.5]])  # the first lies outside the mask
    data = SheetData("s1", np.zeros((300, 300), np.uint8), mask, Affine.identity(), points, (0.0, 0.0), False)
    water = np.zeros((300, 300), dtype=np.uint8)
    water[200, 200] = 1
    rules = {"random_min_distance_m": 30, "random_water_distance_m": 5, "crop_half_m": 20}
    allowed = step.allowed_on(data, water, rules)
    assert not allowed[60, 150] and allowed[71, 150]  # 20 and 31 m from the point outside the mask
    assert not allowed[150, 180] and allowed[150, 181]  # 29.5 and 30.5 m from (150.5, 150.5)
    assert not allowed[200, 204] and allowed[200, 206]
    assert not allowed[~mask].any() and allowed[50:250, 50:250].sum() > 30_000


def test_second_rater_page_holds_the_instruction_and_no_group() -> None:
    step = _step("15", "visibility_sample")
    instruction = Path("config/visibility_instruction.txt").read_text(encoding="utf-8")
    page = step.second_rater_page([("v004", b"png"), ("v017", b"png")], instruction)
    assert "Rate each crop on its own, from the image alone." in page
    assert "white-space: pre-line" in page  # the three levels keep their own lines
    assert page.count('type="radio"') == 2 * (3 + 6)
    assert 'value="open water"' in page
    for word in ("missed", "found", "random", "key.csv", "visibility_key"):
        assert word not in page


SIZE = 120  # pixels of 1 m per side of each synthetic sheet
RULES = {
    "variant": "A",
    "seed": 11,
    "forest_radius_m": 3,
    "open_below": 0.10,
    "woodland_from": 0.75,
    "sample": {
        "missed": {"open": 2, "edge": 0, "woodland": 1},
        "found": {"open": 1, "edge": 0, "woodland": 1},
        "random": {"open": 2, "edge": 0, "woodland": 1},
    },
    "random_pool": 40,
    "random_min_distance_m": 8,
    "random_water_distance_m": 3,
    "crop_half_m": 10,
    "crop_scale": 1,
    "ring_radius_m": 6,
    "rating_batch": 4,
    "second_rater_crops": 3,
    "valid_if": {"min_found_visible": 0.8, "max_random_visible": 0.2},
    "in_class": {"min_found_visible": 0.5, "max_random_visible": 0.2},
    "reading": {"photograph_from": 0.5, "other_source_below": 0.25},
}
PROTOCOL = {
    "split": {"development_folds": [["9Z0b"], ["9Z0a"]]},  # fold order differs from sorted order
    "epochs": 1,
    "samples_per_epoch": 1,
    "seed": 1,
    "match_radius_m": 6,
    "min_peak_distance_m": 3,
}
# Per sheet: west edge, report points (row, col), detections (row, col), a forest box and a water box,
# both as (row0, row1, col0, col1). The water on 9Z0b covers most of it, so its allowed area is far
# smaller than its mask area.
SHEETS = {
    "9Z0a": (
        1000,
        [(30, 30), (30, 80), (80, 30), (85, 85), (60, 100)],
        [(31, 30), (80, 32), (100, 100)],
        (60, 110, 60, 110),
        None,
    ),
    "9Z0b": (5000, [(30, 40), (90, 90), (40, 90)], [(30, 41), (90, 92)], (70, 110, 70, 110), (5, 115, 5, 85)),
}


def _transform(west: float) -> Affine:
    return Affine(1.0, 0.0, west, 0.0, -1.0, 9000.0)


def _box(west: float, rows: tuple[int, int, int, int]) -> shapely.Geometry:
    r0, r1, c0, c1 = rows
    tr = _transform(west)
    (x0, y0), (x1, y1) = tr @ (c0, r0), tr @ (c1, r1)
    return shapely.box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def _inputs(root: Path) -> tuple[Path, Path, Path, Path]:
    """Prepared sheets, a mark layer, fold heatmaps with run.json, crossval.json and the configurations."""
    prepared, model = root / "prepared", root / "model2"
    features, published = [], {}
    for code, (west, points, detections, forest, water) in SHEETS.items():
        mask = np.zeros((SIZE, SIZE), dtype=bool)
        mask[5:115, 5:115] = True
        image = (np.indices((SIZE, SIZE)).sum(axis=0) % 251).astype(np.uint8)
        data = SheetData(code, image, mask, _transform(west), np.array(points, dtype=float), (0.0, 0.0), False)
        save_sheet(data, prepared / f"{code}.npz")
        heat = np.zeros((SIZE, SIZE), dtype=np.float32)
        for r, c in detections:
            heat[r, c] = 0.9
        fold = 1 + [i for i, f in enumerate(PROTOCOL["split"]["development_folds"]) if code in f][0]
        run = {"fold": str(fold), "variant": "A", "epochs": 1, "samples_per_epoch": 1, "seed": 1, "held_out_sheets": [code]}
        (model / "A" / f"fold{fold}" / "heat").mkdir(parents=True, exist_ok=True)
        (model / "A" / f"fold{fold}" / "run.json").write_text(json.dumps(run), encoding="utf-8")
        np.savez(model / "A" / f"fold{fold}" / "heat" / f"{code}.npz", heat=heat)
        peaks = find_peaks(heat, mask, 0.5, 3)[:, :2]
        _, matched = match_pairs(peaks, data.points, 6)
        published[code] = {"detections": len(peaks), "references": len(points), "matched": len(matched)}
        features.append((_box(west, forest), 2645))
        if water is not None:
            features.append((_box(west, water), 2632))
    crossval = {
        "selection": {"status": "not applied"},
        "variants": {"A": {"status": "complete", "chosen_threshold": 0.5, "thresholds": {"0.5": {"sheets": published}}}},
    }
    (model / "crossval.json").write_text(json.dumps(crossval), encoding="utf-8")
    gpkg = _mark_layer(root / "mark.gpkg", features)
    (root / "model_v2.yaml").write_text(yaml.safe_dump(PROTOCOL), encoding="utf-8")
    instruction = Path("config/visibility_instruction.txt").resolve()
    rules = RULES | {"protocol_config": str(root / "model_v2.yaml"), "instruction": str(instruction)}
    (root / "visibility.yaml").write_text(yaml.safe_dump(rules), encoding="utf-8")
    return prepared, model, gpkg, root / "visibility.yaml"


def _expected(step, prepared: Path, model: Path, gpkg: Path) -> tuple[list[Candidate], dict[str, int], list[str]]:
    """The sample drawn by hand in the order the protocol gives."""
    from skanska_smavatten.landcover import forest_polygons, raster_bounds, water_polygons
    from skanska_smavatten.sheets import load_sheet

    codes = [c for fold in PROTOCOL["split"]["development_folds"] for c in fold]
    published = json.loads((model / "crossval.json").read_text())["variants"]["A"]["thresholds"]["0.5"]["sheets"]
    candidates, allowed, forest = [], {}, {}
    for code in codes:
        data = load_sheet(prepared / f"{code}.npz")
        bounds = raster_bounds(data)
        forest[code] = step.burn(forest_polygons(gpkg, bounds), data)
        heat = np.load(model / "A" / ("fold1" if code == "9Z0b" else "fold2") / "heat" / f"{code}.npz")["heat"]
        detections = find_peaks(heat, data.mask, 0.5, 3)[:, :2]
        candidates += step.sheet_candidates(data, detections, forest[code], RULES, PROTOCOL, published[code])[0]
        allowed[code] = step.allowed_on(data, step.burn(water_polygons(gpkg, bounds), data), RULES)

    def stratum(c: Candidate) -> str:
        return forest_class(c.forest_share, RULES["open_below"], RULES["woodland_from"])

    rng = np.random.default_rng(RULES["seed"])
    sample = []
    for group in ("missed", "found"):
        for name in FOREST_CLASSES:
            stratum_pool = [c for c in candidates if c.group == group and stratum(c) == name]
            sample += draw(stratum_pool, RULES["sample"][group][name], rng)
    areas = np.array([allowed[c].sum() for c in codes], dtype=float)
    sizes = dict(zip(codes, map(int, rng.multinomial(RULES["random_pool"], areas / areas.sum())), strict=True))
    pool = []
    for code in codes:
        if sizes[code]:
            for r, c in random_pool(allowed[code], sizes[code], rng):
                pool.append(Candidate(code, int(r), int(c), "random", disc_share(forest[code], int(r), int(c), 3)))
    for name in FOREST_CLASSES:
        sample += draw([c for c in pool if stratum(c) == name], RULES["sample"]["random"][name], rng)
    shuffled = [sample[i] for i in rng.permutation(len(sample))]
    ids = [f"v{k + 1:03d}" for k in range(len(shuffled))]
    second = sorted(ids[i] for i in rng.choice(len(ids), size=RULES["second_rater_crops"], replace=False))
    return shuffled, sizes, second


def _run_step_15(monkeypatch, config: Path, prepared: Path, model: Path, gpkg: Path, out: Path, key: Path) -> None:
    argv = ["15", "--config", str(config), "--prepared", str(prepared), "--model-dir", str(model), "--gpkg", str(gpkg)]
    monkeypatch.setattr(sys, "argv", [*argv, "--out-dir", str(out), "--key-dir", str(key)])
    _step("15", "visibility_sample").main()


def test_step_15_draws_in_the_documented_order_and_step_16_reads_its_key(tmp_path, monkeypatch) -> None:
    prepared, model, gpkg, config = _inputs(tmp_path)
    out, key = tmp_path / "out" / "visibility", tmp_path / "out" / "visibility_key"
    _run_step_15(monkeypatch, config, prepared, model, gpkg, out, key)

    shuffled, sizes, second = _expected(_step("15", "visibility_sample"), prepared, model, gpkg)
    assert sizes["9Z0a"] > 3 * sizes["9Z0b"]  # weighted by allowed area: most of 9Z0b is water
    with (key / "key.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [(r["sheet"], int(r["row"]), int(r["col"]), r["group"]) for r in rows] == [
        (c.sheet, c.row, c.col, c.group) for c in shuffled
    ]
    sample = json.loads((key / "sample.json").read_text(encoding="utf-8"))
    assert sample["second_rater"] == second and sample["random_pool_per_sheet"] == sizes
    assert sorted(p.name for p in (out / "crops").glob("*.png")) == [f"v{k:03d}.png" for k in range(1, len(rows) + 1)]
    assert not (out / "key.csv").exists() and (out / "second_rater.html").exists()
    for r in rows:
        assert r["detection_in_ring"] == str(int(r["nearest_detection_m"] != "" and float(r["nearest_detection_m"]) <= 6))

    lines = "".join(f"{r['id']},{'visible' if r['group'] == 'found' else 'not visible'},open field\n" for r in rows)
    (key / "ratings_claude.csv").write_text("id,visibility,setting\n" + lines, encoding="utf-8")
    (out / "ratings_second_rater.csv").write_text(
        "id,visibility,setting\n" + "".join(f"{i},visible,open field\n" for i in second), encoding="utf-8"
    )
    digest = hashlib.sha256((out / "ratings_second_rater.csv").read_bytes()).hexdigest()
    (tmp_path / "plan.json").write_text(json.dumps([{"second_rater_sha256": digest}]), encoding="utf-8")
    argv = ["17", "--config", str(config), "--key-dir", str(key), "--claude", str(key / "ratings_claude.csv")]
    argv += ["--plan", str(tmp_path / "plan.json")]
    monkeypatch.setattr(sys, "argv", [*argv, "--second", str(out / "ratings_second_rater.csv")])
    _step("17", "visibility_summary").main()
    summary = json.loads((key / "summary.json").read_text(encoding="utf-8"))
    assert summary["by_group"]["found"]["visible_share"] == 1.0 and summary["valid"]["holds"] is True


def test_step_15_checks_the_key_against_the_recorded_hash(tmp_path, monkeypatch) -> None:
    prepared, model, gpkg, config = _inputs(tmp_path)
    first = tmp_path / "first"
    _run_step_15(monkeypatch, config, prepared, model, gpkg, first / "out", first / "key")
    key = (first / "key" / "key.csv").read_bytes()
    rules = yaml.safe_load(config.read_text(encoding="utf-8"))

    config.write_text(yaml.safe_dump(rules | {"key_sha256": "0" * 64}), encoding="utf-8")
    wrong = tmp_path / "wrong"
    with pytest.raises(SystemExit, match="nothing was written"):
        _run_step_15(monkeypatch, config, prepared, model, gpkg, wrong / "out", wrong / "key")
    assert not wrong.exists()

    config.write_text(yaml.safe_dump(rules | {"key_sha256": hashlib.sha256(key).hexdigest()}), encoding="utf-8")
    again = tmp_path / "again"
    _run_step_15(monkeypatch, config, prepared, model, gpkg, again / "out", again / "key")
    assert (again / "key" / "key.csv").read_bytes() == key
    for png in sorted((first / "out" / "crops").glob("*.png")):
        assert (again / "out" / "crops" / png.name).read_bytes() == png.read_bytes()


def test_step_15_keeps_the_key_apart_and_draws_once(tmp_path, monkeypatch) -> None:
    prepared, model, gpkg, config = _inputs(tmp_path)
    out = tmp_path / "out" / "visibility"
    with pytest.raises(SystemExit):
        _run_step_15(monkeypatch, config, prepared, model, gpkg, out, out / "key")
    with pytest.raises(SystemExit):
        _run_step_15(monkeypatch, config, prepared, model, gpkg, out / "crops", out)
    key = tmp_path / "out" / "visibility_key"
    _run_step_15(monkeypatch, config, prepared, model, gpkg, out, key)
    with pytest.raises(SystemExit, match="drawn once"):
        _run_step_15(monkeypatch, config, prepared, model, gpkg, out, key)
