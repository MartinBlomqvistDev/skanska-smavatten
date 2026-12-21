"""Measures how much variant A's out-of-fold macro F1 moves when only the training seed changes.

Reads the crossval.json of protocol 2 and of each seed in config/seed_spread.yaml, written by
pipeline/09_cross_validate.py without and with --seed. Each seed's four folds are scored as in
protocol 2, and each seed takes its own threshold by protocol 2's rule. The step reports:

- each seed's macro F1 at its own threshold and at the threshold protocol 2 chose;
- the mean, the standard deviation and the largest difference between two seeds;
- the margin in macro F1 for the next protocol, by the rule in config/seed_spread.yaml;
- protocol 2's rule for selecting B over A, applied to every ordered pair of seeds. The two
  runs share the data and every setting but the seed, so every pair it selects is a false
  selection. Runs on MPS also vary slightly with the same seed; the spread includes that.

The test sheets are not used. Writes out/model2/seed_spread.json.

Usage:
    python pipeline/19_seed_spread.py --config config/seed_spread.yaml
"""

import argparse
import json
import statistics
from itertools import combinations, permutations
from pathlib import Path

import yaml

from skanska_smavatten.crossval import SheetScore, seed_run, select_b, summarise


def read_seed(path: Path, variant: str, seed: int, sheets: list[str]) -> tuple[float, dict[float, list[SheetScore]]]:
    """One seed's chosen threshold and its per-sheet scores at every threshold.

    Args:
        path: The seed's crossval.json.
        variant: The variant to read.
        seed: The seed every fold must have been trained with.
        sheets: The development sheets every threshold must cover.

    Raises:
        SystemExit: If the file is missing, or the variant is incomplete, was trained with
            another seed or covers other sheets.
    """
    if not path.exists():
        raise SystemExit(f"{path} is missing; train the four folds and run pipeline/09_cross_validate.py for seed {seed}")
    result = json.loads(path.read_text(encoding="utf-8"))["variants"][variant]
    if result["status"] != "complete" or {fold["seed"] for fold in result["folds"]} != {seed}:
        raise SystemExit(f"{path}: variant {variant} is not complete with seed {seed}")
    scores = {
        float(t): [SheetScore(sheet=code, threshold=float(t), **s) for code, s in entry["sheets"].items()]
        for t, entry in result["thresholds"].items()
    }
    if any(sorted(s.sheet for s in at) != sorted(sheets) for at in scores.values()):
        raise SystemExit(f"{path}: the scores do not cover the {len(sheets)} development sheets")
    return float(result["chosen_threshold"]), scores


def spread(macro_f1: dict[int, float]) -> dict:
    """Mean, standard deviation (n - 1) and largest difference between two seeds of the macro F1."""
    values = list(macro_f1.values())
    return {
        "per_seed": {str(seed): value for seed, value in macro_f1.items()},
        "mean": statistics.fmean(values),
        "sd": statistics.stdev(values),
        "largest_difference": max(abs(a - b) for a, b in combinations(values, 2)),
    }


def main() -> None:
    """Compares the seeds and writes seed_spread.json."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config/seed_spread.yaml"))
    parser.add_argument("--model-dir", type=Path, default=Path("out/model2"))
    args = parser.parse_args()
    rules = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    protocol = yaml.safe_load(Path(rules["protocol_config"]).read_text(encoding="utf-8"))
    variant, sheets = rules["variant"], [code for fold in protocol["split"]["development_folds"] for code in fold]

    folders = {protocol["seed"]: args.model_dir}
    folders |= {seed: seed_run(protocol, seed, args.model_dir)[1] for seed in rules["seeds"]}
    runs = {seed: read_seed(folder / "crossval.json", variant, seed, sheets) for seed, folder in folders.items()}
    own = {seed: runs[seed][1][runs[seed][0]] for seed in runs}
    fixed = runs[protocol["seed"]][0]

    rule = protocol["select_b_if"]
    limits = (rule["min_macro_f1_gain"], rule["min_sheets_better"], rule["max_vanished_recall_drop"])
    pairs = [
        {"from": a, "to": b, "selected": s.b_selected, "values": {c.name: c.value for c in s.conditions}}
        for a, b in permutations(own, 2)
        for s in [select_b(own[a], own[b], *limits)]
    ]
    at_own_threshold = spread({seed: summarise(scores).macro_f1 for seed, scores in own.items()})
    report = {
        "variant": variant,
        "thresholds": {str(seed): runs[seed][0] for seed in runs},
        "own_threshold": at_own_threshold,
        "fixed_threshold": {"threshold": fixed} | spread({s: summarise(runs[s][1][fixed]).macro_f1 for s in runs}),
        "next_margin": max(rule["min_macro_f1_gain"], at_own_threshold["largest_difference"]),
        "selection_between_seeds": {"rule": rule, "pairs": pairs, "selected": sum(p["selected"] for p in pairs)},
    }
    out = args.model_dir / "seed_spread.json"
    out.write_bytes((json.dumps(report, indent=2) + "\n").encode("utf-8"))

    print(f"{'seed':<10} {'threshold':>9} {'macro F1':>9} {f'at {fixed}':>9}")
    for seed in runs:
        at_own, at_fixed = report["own_threshold"]["per_seed"][str(seed)], report["fixed_threshold"]["per_seed"][str(seed)]
        print(f"{seed:<10} {runs[seed][0]:>9} {at_own:>9.3f} {at_fixed:>9.3f}")
    for name in ("own_threshold", "fixed_threshold"):
        s = report[name]
        print(f"{name}: mean {s['mean']:.3f}, sd {s['sd']:.3f}, largest difference {s['largest_difference']:.3f}")
    selected = report["selection_between_seeds"]["selected"]
    print(f"protocol 2's rule selects one seed over another in {selected} of {len(pairs)} ordered pairs")
    print(f"the next protocol's margin in macro F1: {report['next_margin']:.3f}")
    print(f"wrote {out.as_posix()}")


if __name__ == "__main__":
    main()
