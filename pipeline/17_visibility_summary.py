"""Summarises the ratings of the visibility check as docs/visibility_protocol.md sets out.

Reads the key and sample.json that pipeline/15_visibility_sample.py wrote, Claude's ratings and
the second rater's ratings: CSVs with the columns id, visibility and setting. Claude's ratings
may lack crops only in whole rating batches, the batches that failed both attempts the protocol
allows; those crops are left out of every share. The second rater must have rated every crop
on the second rater's list, and the summary is not written without those ratings or if their
file differs from the one the rating plan recorded before the first batch went to Claude. A crop rated
twice, a crop outside the sample or a rating outside the protocol's levels stops the run.

Counts visible, possible and not visible for each group, by forest class, by setting in the
1940s photograph and by rating batch, each share of visible with a Wilson 95 % interval. For the
missed points it also counts them by forest class and setting together, and by forest class
without the points that have a detection within the matching radius. It checks the validity bar
on the found and random points of all classes together, and each forest class's own found and
random points against the per-class limits; a group or class with no rated control does not
pass. A forest class is read only when the bar holds and the class passes its own controls; it
then gets the reading the protocol fixes, marked firm when the whole interval falls in the
reading's band. Every class's missed share is given beside its random share. The agreement between
Claude and the second rater on the same crops is given as the share of equal ratings and Cohen's
kappa: on the three levels of visibility, on visible against the other two, and on the setting.

Writes <key-dir>/summary.json and <key-dir>/key_public.csv, the key without positions, and
prints the tables.

Usage:
    python pipeline/17_visibility_summary.py --config config/visibility.yaml --plan <folder>/rating_plan.json
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import yaml

from skanska_smavatten.visibility import (
    FOREST_CLASSES,
    GROUPS,
    SETTINGS,
    VISIBILITY,
    cohen_kappa,
    read_ratings,
    reading,
    wilson_interval,
)

# Columns of key.csv that are committed after the ratings; the positions are left out.
PUBLIC_COLUMNS = ("id", "sheet", "group", "forest_share", "forest_class", "nearest_detection_m", "detection_in_ring")


def batch_of(crop_id: str, size: int) -> str:
    """The rating batch of a crop: v001 to v0<size> are batch 01, and so on."""
    return f"{(int(crop_id[1:]) - 1) // size + 1:02d}"


def unrated_batches(ids: list[str], rated: set[str], size: int) -> list[str]:
    """The batches left wholly unrated.

    Raises:
        SystemExit: If a batch is only partly rated, which the protocol does not allow.
    """
    batches: dict[str, list[str]] = {}
    for crop_id in ids:
        batches.setdefault(batch_of(crop_id, size), []).append(crop_id)
    partial = sorted(b for b, members in batches.items() if 0 < sum(i not in rated for i in members) < len(members))
    if partial:
        raise SystemExit(f"batches {partial} are partly rated; a batch is rated whole or not at all")
    return sorted(b for b, members in batches.items() if not any(i in rated for i in members))


def tally(ids: list[str], ratings: dict[str, dict[str, str]]) -> dict:
    """Counts of each visibility level among the rated ids, and the share of visible with its interval."""
    rated = [i for i in ids if i in ratings]
    counts = {level: sum(ratings[i]["visibility"] == level for i in rated) for level in VISIBILITY}
    out: dict = {"n": len(rated), "unrated": len(ids) - len(rated), **counts}
    if rated:
        low, high = wilson_interval(counts["visible"], len(rated))
        out |= {"visible_share": counts["visible"] / len(rated), "visible_low": low, "visible_high": high}
    return out


def agreement(first: list[str], second: list[str], labels: tuple[str, ...]) -> dict:
    """Share of equal ratings and Cohen's kappa of two raters over the same crops; None for both when there are none."""
    if not first:
        return {"n": 0, "equal_share": None, "kappa": None}
    equal = sum(a == b for a, b in zip(first, second, strict=True)) / len(first)
    return {"n": len(first), "equal_share": equal, "kappa": cohen_kappa(first, second, labels)}


def summarise(rules: dict, key: dict[str, dict], claude: dict, second: dict, listed: list[str]) -> dict:
    """Every table, check and reading of the protocol, from the key and the ratings.

    Args:
        rules: config/visibility.yaml.
        key: The rows of key.csv by crop id.
        claude: Claude's ratings by crop id.
        second: The second rater's ratings by crop id.
        listed: The crop ids on the second rater's list.

    Returns:
        The summary that summary.json holds.
    """

    def ids(group: str, forest: str | None = None) -> list[str]:
        return [i for i, row in key.items() if row["group"] == group and forest in (None, row["forest_class"])]

    size = rules["rating_batch"]
    by_group = {g: tally(ids(g), claude) for g in GROUPS}
    by_forest = {g: {f: tally(ids(g, f), claude) for f in FOREST_CLASSES} for g in GROUPS}
    by_setting = {
        g: {s: tally([i for i in ids(g) if i in claude and claude[i]["setting"] == s], claude) for s in SETTINGS}
        for g in GROUPS
    }
    batches = sorted({batch_of(i, size) for i in key})
    by_batch = {b: {g: tally([i for i in ids(g) if batch_of(i, size) == b], claude) for g in GROUPS} for b in batches}
    crossed = {
        f: {s: tally([i for i in ids("missed", f) if i in claude and claude[i]["setting"] == s], claude) for s in SETTINGS}
        for f in FOREST_CLASSES
    }
    without_detection = {
        f: tally([i for i in ids("missed", f) if key[i]["detection_in_ring"] == "0"], claude) for f in FOREST_CLASSES
    }

    bar = rules["valid_if"]
    found_share = by_group["found"].get("visible_share")
    random_share = by_group["random"].get("visible_share")
    valid = {
        "found_visible": found_share,
        "min_found_visible": bar["min_found_visible"],
        "random_visible": random_share,
        "max_random_visible": bar["max_random_visible"],
        "holds": found_share is not None
        and random_share is not None
        and found_share >= bar["min_found_visible"]
        and random_share <= bar["max_random_visible"],
    }

    cut, limits = rules["reading"], rules["in_class"]
    readings = {}
    for f in FOREST_CLASSES:
        missed, found_f, random_f = (by_forest[g][f] for g in GROUPS)
        found_f_share, random_f_share = found_f.get("visible_share"), random_f.get("visible_share")
        passes = (
            found_f_share is not None
            and random_f_share is not None
            and found_f_share >= limits["min_found_visible"]
            and random_f_share <= limits["max_random_visible"]
        )
        used = bool(valid["holds"] and passes and missed["n"])
        entry = {
            "missed_visible": missed.get("visible_share"),
            "found_visible": found_f_share,
            "random_visible": random_f_share,
            "passes_own_controls": passes,
            "used": used,
            "reading": None,
            "firm": False,
        }
        if used:
            name, firm = reading(
                missed["visible_low"],
                missed["visible_high"],
                missed["visible_share"],
                cut["photograph_from"],
                cut["other_source_below"],
            )
            entry |= {"reading": name, "firm": firm}
        readings[f] = entry

    both = [i for i in listed if i in claude]
    vis_a = [claude[i]["visibility"] for i in both]
    vis_b = [second[i]["visibility"] for i in both]
    binary_a = ["visible" if v == "visible" else "not visible" for v in vis_a]
    binary_b = ["visible" if v == "visible" else "not visible" for v in vis_b]
    return {
        "unrated": sorted(set(key) - set(claude)),
        "unrated_batches": unrated_batches(sorted(key), set(claude), size),
        "by_group": by_group,
        "by_group_and_forest": by_forest,
        "by_group_and_setting": by_setting,
        "by_batch": by_batch,
        "missed_by_forest_and_setting": crossed,
        "missed_without_detection_in_ring": without_detection,
        "valid": valid,
        "readings": readings,
        "agreement": {
            "visibility": agreement(vis_a, vis_b, VISIBILITY),
            "visible_or_not": agreement(binary_a, binary_b, ("visible", "not visible")),
            "setting": agreement([claude[i]["setting"] for i in both], [second[i]["setting"] for i in both], SETTINGS),
        },
    }


def number(value: float | None) -> str:
    """A share for printing, or a dash when there is none."""
    return "-" if value is None else f"{value:.2f}"


def print_table(title: str, rows: dict[str, dict]) -> None:
    """Prints one table of counts and shares of visible."""
    print(f"\n{title}")
    print(f"{'':>28} {'n':>4} {'visible':>8} {'possible':>9} {'not':>5}  share and 95 % interval")
    for name, t in rows.items():
        share = f"{t['visible_share']:.2f} ({t['visible_low']:.2f} to {t['visible_high']:.2f})" if t["n"] else "-"
        print(f"{name:>28} {t['n']:>4} {t['visible']:>8} {t['possible']:>9} {t['not visible']:>5}  {share}")


def write_public_key(key: dict[str, dict], path: Path) -> None:
    """The key without positions, in crop order."""
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(PUBLIC_COLUMNS)
        for crop_id in sorted(key):
            writer.writerow([key[crop_id][c] for c in PUBLIC_COLUMNS])


def main() -> None:
    """Writes summary.json and key_public.csv from the key and the ratings, and prints the tables."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config/visibility.yaml"))
    parser.add_argument("--key-dir", type=Path, default=Path("out/visibility_key"))
    parser.add_argument("--claude", type=Path, default=Path("out/visibility_key/ratings_claude.csv"))
    parser.add_argument("--second", type=Path, default=Path("out/visibility/ratings_second_rater.csv"))
    parser.add_argument("--plan", type=Path, required=True, help="the rating plan that step 16 wrote")
    args = parser.parse_args()
    if not args.second.exists():
        parser.error(f"{args.second} is missing; the summary is written only once the second rater has rated")
    second_sha256 = hashlib.sha256(args.second.read_bytes()).hexdigest()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if not plan or any(e.get("second_rater_sha256") != second_sha256 for e in plan):
        parser.error(f"{args.second} is not the file the rating plan recorded before the first batch went to Claude")
    rules = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    with (args.key_dir / "key.csv").open(encoding="utf-8") as fh:
        key = {row["id"]: row for row in csv.DictReader(fh)}
    listed = json.loads((args.key_dir / "sample.json").read_text(encoding="utf-8"))["second_rater"]
    claude = read_ratings(args.claude, set(key), complete=False)
    second = read_ratings(args.second, set(listed), complete=True)
    summary = summarise(rules, key, claude, second, listed) | {"second_rater_sha256": second_sha256}

    print(f"{len(summary['unrated'])} crops unrated by Claude, in batches {summary['unrated_batches']}")
    print_table("Visibility by group (Claude)", summary["by_group"])
    for g in GROUPS:
        print_table(f"{g.capitalize()} points by today's forest", summary["by_group_and_forest"][g])
    for g in GROUPS:
        print_table(f"{g.capitalize()} points by setting in the 1940s photograph", summary["by_group_and_setting"][g])
    for b, groups in summary["by_batch"].items():
        print_table(f"Batch {b}", groups)
    print_table("Missed points without a detection within the ring", summary["missed_without_detection_in_ring"])
    valid = summary["valid"]
    print(
        f"\nValidity bar {'holds' if valid['holds'] else 'does not hold'}:"
        f" found rated visible {number(valid['found_visible'])} (at least {valid['min_found_visible']}),"
        f" random rated visible {number(valid['random_visible'])} (at most {valid['max_random_visible']})"
    )
    for f, r in summary["readings"].items():
        strength = "firm" if r["firm"] else "tentative"
        label = f"read as {r['reading']} ({strength})" if r["used"] else "not read"
        print(
            f"{f}: {label}; missed visible {number(r['missed_visible'])},"
            f" found visible {number(r['found_visible'])}, random visible {number(r['random_visible'])}"
        )
    for name, a in summary["agreement"].items():
        kappa = "undefined" if a["kappa"] is None else f"{a['kappa']:.2f}"
        print(f"Agreement on {name}, {a['n']} crops: equal {number(a['equal_share'])}, kappa {kappa}")
    out = args.key_dir / "summary.json"
    out.write_bytes((json.dumps(summary, indent=2) + "\n").encode("utf-8"))
    write_public_key(key, args.key_dir / "key_public.csv")
    print(f"wrote {out.as_posix()} and {(args.key_dir / 'key_public.csv').as_posix()}")


if __name__ == "__main__":
    main()
