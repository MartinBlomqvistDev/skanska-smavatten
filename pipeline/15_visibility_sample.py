"""Draws the sample of the visibility check and writes its crops of the 1940s photograph.

The rules are in docs/visibility_protocol.md and config/visibility.yaml. Only the 23 development
sheets of protocol 2 are read; the test sheets stay untouched.

Each development sheet's out-of-fold heatmap of the variant protocol 2 selected gives detections
at its chosen threshold, matched to the report points inside the sheet mask as in the
cross-validation. The sheets are read as prepared for it, each with the offset logged in
data/prepared/prepared.json, and every sheet's detections, report points and matches must equal
those in out/model2/crossval.json. A report point is found when it is matched, missed otherwise.

Every point gets today's forest share: the share of the pixels within the configured radius
whose centres lie in a forest polygon of Topografi 10's mark layer (Barr- och blandskog and
Lövskog). The share classes the point as open, edge or woodland.

Random points come from a pool drawn uniformly over the allowed pixels of all development
sheets: inside the sheet mask, at least the configured distance from every 1940s report point of
the same sheet, and farther than the configured distance from today's water in the mark layer
(Hav, Sjö, Vattendragsyta and Anlagt vatten). The pool's size per sheet is drawn from a
multinomial with probabilities proportional to the sheets' allowed areas.

One generator, seeded from the configuration, is used in this order: the missed points of each
forest class (open, edge, woodland), the found points of each forest class, the pool's size per
sheet, the pool sheet by sheet, the random points of each forest class from the pool, the order
of the crops, and the crops for the second rater. Sheets are taken in the fold order of the
protocol 2 configuration. Each stratum is drawn from its candidates sorted by sheet, row and
column. The crops are named v001, v002 and so on in the shuffled order. Nothing in a crop or its
name tells which group it belongs to.

Writes:

- <out-dir>/crops/<id>.png: the 1940s photograph around the point, plain and with a ring of the
  matching radius; no text in the file;
- <out-dir>/second_rater.html: a page on which the author rates the second rater's crops, with
  the raters' instruction, and saves the ratings as a CSV;
- <key-dir>/key.csv: each crop's sheet, position, group, forest share, distance to the nearest
  detection and whether that detection lies within the matching radius; the raters never see it;
- <key-dir>/sample.json: the rules used, the number of candidates in each stratum, the pool and
  the second rater's crops.

The key is built before anything is written. If the configuration records a SHA-256 for it and
the key's differs, the step stops without writing anything.

Usage:
    python pipeline/15_visibility_sample.py --config config/visibility.yaml
"""

import argparse
import base64
import csv
import hashlib
import html
import io
import json
import math
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from rasterio.features import rasterize
from scipy.spatial import cKDTree

from skanska_smavatten.crossval import inside_mask, out_of_fold_heatmaps
from skanska_smavatten.heldout import selected_model2
from skanska_smavatten.landcover import forest_polygons, raster_bounds, water_polygons
from skanska_smavatten.model import find_peaks, match_pairs
from skanska_smavatten.sheets import SheetData, load_sheet
from skanska_smavatten.visibility import (
    FOREST_CLASSES,
    SETTINGS,
    VISIBILITY,
    Candidate,
    allowed_random,
    crop_fits,
    disc_share,
    draw,
    forest_class,
    random_pool,
    render_crop,
)


def burn(polygons: list, data: SheetData) -> np.ndarray:
    """Polygons burnt onto a sheet's grid, 1 where a pixel centre lies in one."""
    if not polygons:
        return np.zeros(data.mask.shape, dtype=np.uint8)
    return rasterize(((p, 1) for p in polygons), out_shape=data.mask.shape, transform=data.transform, dtype="uint8")


def detections_on(data: SheetData, heat: np.ndarray, threshold: float, protocol: dict) -> np.ndarray:
    """The sheet's detections at the threshold, as (row, col).

    Raises:
        SystemExit: If the sheet is not on a north-up 1 m grid.
    """
    tr = data.transform
    if not (math.isclose(tr.a, 1.0, abs_tol=1e-6) and math.isclose(tr.e, -1.0, abs_tol=1e-6) and tr.b == tr.d == 0):
        raise SystemExit(f"{data.sheet} is not on a north-up 1 m grid; distances in metres would not be pixels")
    return find_peaks(heat, data.mask, threshold, int(protocol["min_peak_distance_m"]))[:, :2]


def nearest(detections: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Distance from each point to the nearest detection, in pixels; infinite when there is none."""
    if len(detections) == 0:
        return np.full(len(points), np.inf)
    return cKDTree(detections).query(points)[0]


def sheet_candidates(
    data: SheetData, detections: np.ndarray, forest: np.ndarray, rules: dict, protocol: dict, published: dict
) -> tuple[list[Candidate], dict[tuple[int, int], float]]:
    """The found and missed report points of one sheet, each with its forest share.

    Args:
        data: The prepared sheet.
        detections: Its out-of-fold detections at the threshold, as (row, col).
        forest: Today's forest on its grid.
        rules: config/visibility.yaml.
        protocol: The protocol 2 configuration.
        published: The sheet's counts at the threshold in crossval.json.

    Returns:
        One candidate per report point inside the sheet mask, at the point's pixel, and each
        point's distance to the nearest detection from its exact position, keyed by (row, col).

    Raises:
        SystemExit: If the counts differ from crossval.json, or a point's crop does not fit.
    """
    refs = data.points[inside_mask(data.points, data.mask)]
    _, matched = match_pairs(detections, refs, protocol["match_radius_m"])
    counts = (len(detections), len(refs), len(matched))
    expected = (published["detections"], published["references"], published["matched"])
    if counts != expected:
        raise SystemExit(f"{data.sheet}: detections, report points and matches are {counts}; crossval.json has {expected}")
    found = np.zeros(len(refs), dtype=bool)
    found[matched] = True
    pixels = refs.round().astype(int)
    out, distances = [], {}
    for (row, col), hit, d in zip(pixels, found, nearest(detections, refs), strict=True):
        if not crop_fits(row, col, rules["crop_half_m"], data.image.shape):
            raise SystemExit(f"the crop around report point ({row}, {col}) on {data.sheet} does not fit the raster")
        share = disc_share(forest, row, col, rules["forest_radius_m"])
        out.append(Candidate(data.sheet, int(row), int(col), "found" if hit else "missed", share))
        distances[(int(row), int(col))] = float(d)
    return out, distances


def allowed_on(data: SheetData, water: np.ndarray, rules: dict) -> np.ndarray:
    """The pixels of a sheet from which random points may be drawn, under the configured distances."""
    return allowed_random(
        data.mask,
        data.points,
        water,
        rules["random_min_distance_m"],
        rules["random_water_distance_m"],
        rules["crop_half_m"],
    )


def png_bytes(rgb: np.ndarray) -> bytes:
    """An RGB array as PNG bytes, without text chunks."""
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    return buffer.getvalue()


def second_rater_page(crops: list[tuple[str, bytes]], instruction: str) -> str:
    """A self-contained page on which each crop gets a visibility and a setting, saved as a CSV.

    Args:
        crops: (id, PNG bytes) of each crop, in the order shown.
        instruction: The raters' instruction, shown above the crops.

    Returns:
        The HTML of the page.
    """

    def radios(name: str, options: tuple[str, ...]) -> str:
        return " ".join(
            f'<label><input type="radio" name="{name}" value="{html.escape(o)}"> {html.escape(o)}</label>' for o in options
        )

    paragraphs = "\n".join(f"<p>{html.escape(p)}</p>" for p in instruction.strip().split("\n\n"))
    items = "\n".join(
        f'<section data-id="{i}"><h2>{i}</h2>'
        f'<img src="data:image/png;base64,{base64.b64encode(png).decode()}" alt="Crop {i}">'
        f"<p>Visibility: {radios(i + '-v', VISIBILITY)}</p><p>Setting: {radios(i + '-s', SETTINGS)}</p></section>"
        for i, png in crops
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Visibility check: second rater</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 2rem; color: #111; background: #fff; }}
section {{ margin-bottom: 3rem; }}
img {{ max-width: 100%; height: auto; display: block; }}
p {{ white-space: pre-line; }}
label {{ margin-right: 1rem; white-space: nowrap; }}
button {{ font-size: 1rem; padding: 0.5rem 1rem; }}
</style>
</head>
<body>
<h1>Visibility check: second rater</h1>
{paragraphs}
<p>Rate every crop below in this way. When all are rated, save the CSV and put it in out/visibility/.</p>
{items}
<p><button id="save">Save ratings_second_rater.csv</button> <span id="status"></span></p>
<script>
document.getElementById("save").addEventListener("click", () => {{
  const rows = ["id,visibility,setting"];
  const missing = [];
  for (const s of document.querySelectorAll("section")) {{
    const id = s.dataset.id;
    const v = s.querySelector(`input[name="${{id}}-v"]:checked`);
    const t = s.querySelector(`input[name="${{id}}-s"]:checked`);
    if (!v || !t) {{ missing.push(id); continue; }}
    rows.push(`${{id}},${{v.value}},${{t.value}}`);
  }}
  if (missing.length) {{
    document.getElementById("status").textContent = "Not yet rated: " + missing.join(", ");
    return;
  }}
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([rows.join("\\n") + "\\n"], {{type: "text/csv"}}));
  link.download = "ratings_second_rater.csv";
  link.click();
}});
</script>
</body>
</html>
"""


def main() -> None:
    """Draws the sample, writes the crops, the second rater's page, the key and sample.json."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config/visibility.yaml"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--model-dir", type=Path, default=Path("out/model2"))
    parser.add_argument("--gpkg", type=Path, default=Path("data/topografi10/mark/mark_ln12.gpkg"))
    parser.add_argument("--out-dir", type=Path, default=Path("out/visibility"))
    parser.add_argument("--key-dir", type=Path, default=Path("out/visibility_key"))
    args = parser.parse_args()
    rules = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    protocol = yaml.safe_load(Path(rules["protocol_config"]).read_text(encoding="utf-8"))
    instruction = Path(rules["instruction"]).read_text(encoding="utf-8")
    if not args.gpkg.exists():
        parser.error(f"{args.gpkg} is missing; it is the mark layer of Topografi 10 Nedladdning, vektor")
    out_dir, key_dir = args.out_dir.resolve(), args.key_dir.resolve()
    if out_dir.is_relative_to(key_dir) or key_dir.is_relative_to(out_dir):
        parser.error("--key-dir and --out-dir must lie apart, so that the raters' folder holds no key")
    if (args.key_dir / "key.csv").exists():
        raise SystemExit(f"{args.key_dir / 'key.csv'} exists; the sample is drawn once")
    if rules["ring_radius_m"] != protocol["match_radius_m"]:
        raise SystemExit("the ring radius must equal the matching radius of protocol 2")

    crossval = json.loads((args.model_dir / "crossval.json").read_text(encoding="utf-8"))
    variant, threshold = selected_model2(crossval)
    if variant != rules["variant"]:
        raise SystemExit(f"protocol 2 selected variant {variant}; config/visibility.yaml names {rules['variant']}")
    published = crossval["variants"][variant]["thresholds"][str(threshold)]["sheets"]
    heat_paths, _ = out_of_fold_heatmaps(args.model_dir / variant, protocol)
    codes = [code for fold in protocol["split"]["development_folds"] for code in fold]

    def heat(code: str) -> np.ndarray:
        return np.load(heat_paths[code])["heat"].astype(np.float32)

    transforms, allowed_area, candidates, distances = {}, {}, [], {}
    for code in codes:
        data = load_sheet(args.prepared / f"{code}.npz")
        bounds = raster_bounds(data)
        detections = detections_on(data, heat(code), threshold, protocol)
        forest = burn(forest_polygons(args.gpkg, bounds), data)
        here, near = sheet_candidates(data, detections, forest, rules, protocol, published[code])
        candidates += here
        distances |= {(code, *k): v for k, v in near.items()}
        allowed = allowed_on(data, burn(water_polygons(args.gpkg, bounds), data), rules)
        transforms[code], allowed_area[code] = data.transform, int(allowed.sum())
        print(f"{code}: {len(here)} report points, {allowed_area[code]} allowed pixels for random points", flush=True)

    def stratum(c: Candidate) -> str:
        return forest_class(c.forest_share, rules["open_below"], rules["woodland_from"])

    rng = np.random.default_rng(rules["seed"])
    sample: list[Candidate] = []
    available: dict[str, int] = {}
    for group in ("missed", "found"):
        for name in FOREST_CLASSES:
            pool = [c for c in candidates if c.group == group and stratum(c) == name]
            available[f"{group} {name}"] = len(pool)
            sample += draw(pool, rules["sample"][group][name], rng)

    weights = np.array([allowed_area[c] for c in codes], dtype=float)
    sizes = rng.multinomial(rules["random_pool"], weights / weights.sum())
    pool_per_sheet = dict(zip(codes, map(int, sizes), strict=True))
    random_candidates: list[Candidate] = []
    for code in codes:
        if pool_per_sheet[code] == 0:
            continue
        data = load_sheet(args.prepared / f"{code}.npz")
        bounds = raster_bounds(data)
        allowed = allowed_on(data, burn(water_polygons(args.gpkg, bounds), data), rules)
        forest = burn(forest_polygons(args.gpkg, bounds), data)
        drawn = random_pool(allowed, pool_per_sheet[code], rng)
        detections = detections_on(data, heat(code), threshold, protocol)
        for (row, col), d in zip(drawn, nearest(detections, drawn), strict=True):
            share = disc_share(forest, int(row), int(col), rules["forest_radius_m"])
            random_candidates.append(Candidate(code, int(row), int(col), "random", share))
            distances[(code, int(row), int(col))] = float(d)
    for name in FOREST_CLASSES:
        pool = [c for c in random_candidates if stratum(c) == name]
        available[f"random {name}"] = len(pool)
        sample += draw(pool, rules["sample"]["random"][name], rng)

    shuffled = [sample[i] for i in rng.permutation(len(sample))]
    ids = [f"v{k + 1:03d}" for k in range(len(shuffled))]
    second = sorted(ids[i] for i in rng.choice(len(ids), size=rules["second_rater_crops"], replace=False))

    key = io.StringIO()
    writer = csv.writer(key, lineterminator="\n")
    header = ["id", "sheet", "row", "col", "easting", "northing", "group", "forest_share", "forest_class"]
    writer.writerow([*header, "nearest_detection_m", "detection_in_ring"])
    for crop_id, c in zip(ids, shuffled, strict=True):
        east, north = transforms[c.sheet] @ (c.col + 0.5, c.row + 0.5)
        d = distances[(c.sheet, c.row, c.col)]
        row = [crop_id, c.sheet, c.row, c.col, round(east, 1), round(north, 1), c.group, round(c.forest_share, 4)]
        near = f"{d:.2f}" if math.isfinite(d) else ""
        writer.writerow([*row, stratum(c), near, int(d <= protocol["match_radius_m"])])
    key_bytes = key.getvalue().encode("utf-8")
    digest = hashlib.sha256(key_bytes).hexdigest()
    if rules.get("key_sha256") and digest != rules["key_sha256"]:
        raise SystemExit(
            f"the key's SHA-256 is {digest}, not the {rules['key_sha256']} the config records; nothing was written"
        )

    crop_dir = args.out_dir / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    args.key_dir.mkdir(parents=True, exist_ok=True)
    pngs = {}
    for code in sorted({c.sheet for c in shuffled}):
        image = load_sheet(args.prepared / f"{code}.npz").image
        for crop_id, c in zip(ids, shuffled, strict=True):
            if c.sheet == code:
                rgb = render_crop(image, c.row, c.col, rules["crop_half_m"], rules["crop_scale"], rules["ring_radius_m"])
                pngs[crop_id] = png_bytes(rgb)
                (crop_dir / f"{crop_id}.png").write_bytes(pngs[crop_id])
    page = second_rater_page([(i, pngs[i]) for i in second], instruction)
    (args.out_dir / "second_rater.html").write_bytes(page.encode("utf-8"))

    (args.key_dir / "key.csv").write_bytes(key_bytes)
    summary = {
        "rules": {**rules, "threshold": threshold},
        "candidates": available,
        "random_pool_per_sheet": pool_per_sheet,
        "second_rater": second,
    }
    (args.key_dir / "sample.json").write_bytes((json.dumps(summary, indent=2) + "\n").encode("utf-8"))
    print(f"wrote {len(ids)} crops to {crop_dir.as_posix()} and the key to {args.key_dir.as_posix()}, SHA-256 {digest}")
    print(f"candidates per stratum: {available}")


if __name__ == "__main__":
    main()
