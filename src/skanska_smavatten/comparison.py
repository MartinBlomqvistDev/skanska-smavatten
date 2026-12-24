"""Comparison of models A and C over the development sheets (docs/model_protocol_v3.md).

Scores of one model and seed in one period are held as arrays over sheets and thresholds. Every
result is a mean over the training seeds. Intervals come from drawing whole sheets; the same
draws are used for both models and all seeds.
"""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from skanska_smavatten.crossval import TOLERANCE, Condition
from skanska_smavatten.later_scoring import estimate, f1_from_counts, pooled_ratio
from skanska_smavatten.visibility import FOREST_CLASSES

Measure = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class PeriodCounts:
    """One model and seed scored on the held-out photographs of one period.

    Attributes:
        detections: Detections per sheet and threshold, shape (sheets, thresholds).
        references: The report's points inside the mask per sheet, shape (sheets,).
        matched: Points matched one to one per sheet and threshold, shape (sheets, thresholds).
    """

    detections: np.ndarray
    references: np.ndarray
    matched: np.ndarray

    def f1(self) -> np.ndarray:
        """F1 per sheet and threshold."""
        return f1_from_counts(self.detections, np.broadcast_to(self.references[:, None], self.matched.shape), self.matched)


def common_threshold(scores: Sequence[PeriodCounts]) -> int:
    """Index of the threshold with the highest mean of the periods' macro F1; on a tie, the first.

    Args:
        scores: One entry per period, all over the same thresholds in rising order.
    """
    means = np.mean([s.f1().mean(axis=0) for s in scores], axis=0)
    return int(np.flatnonzero(means >= means.max() - TOLERANCE)[0])


def neighbours(index: int, n: int) -> list[int]:
    """The threshold indices just below and just above one, where they exist."""
    return [i for i in (index - 1, index + 1) if 0 <= i < n]


def seed_mean(measures: Sequence[Measure]) -> Measure:
    """The mean over seeds of a measure that is computed on the same drawn sheets for each seed."""
    return lambda draws: np.mean([measure(draws) for measure in measures], axis=0)


def select_c(macro_f1_2000: float, macro_f1_1940: float, rule: dict) -> list[Condition]:
    """The two conditions for selecting C over A, on C's macro F1 as a mean over the seeds."""
    gain, floor = rule["min_macro_f1_2000_above"], rule["min_macro_f1_1940"]
    return [
        Condition(name="macro_f1_2000", rule="above", value=macro_f1_2000, limit=gain, holds=macro_f1_2000 > gain),
        Condition(name="macro_f1_1940", rule="at least", value=macro_f1_1940, limit=floor, holds=macro_f1_1940 >= floor),
    ]


def follows_change(auc_low: float, over_1940_low: float, recall_ratio: float, rule: dict) -> list[Condition]:
    """The conditions for saying that a selected C follows the change on the development sheets.

    Args:
        auc_low: Lower end of the interval of the AUC in the 2000s photographs.
        over_1940_low: Lower end of the interval of that AUC minus the one in the 1940s photographs.
        recall_ratio: Pooled recall in the 2000s photographs divided by that in the 1940s ones.
        rule: follows_change_if in config/model_v3.yaml.

    Returns:
        The two conditions on the AUC, and the ratio's lower and upper limit.
    """
    low, high = rule["recall_ratio_2000_to_1940"]
    auc, over = rule["auc_2000_above"], rule["auc_2000_minus_1940_above"]
    return [
        Condition(name="auc_2000_low", rule="above", value=auc_low, limit=auc, holds=auc_low > auc),
        Condition(name="auc_2000_minus_1940_low", rule="above", value=over_1940_low, limit=over, holds=over_1940_low > over),
        Condition(name="recall_ratio", rule="at least", value=recall_ratio, limit=low, holds=recall_ratio >= low),
        Condition(name="recall_ratio", rule="at most", value=recall_ratio, limit=high, holds=recall_ratio <= high),
    ]


def selection_margin(macro_f1: Sequence[float], minimum: float) -> float:
    """The larger of a minimum and the largest difference between two seeds."""
    return max(minimum, max(macro_f1) - min(macro_f1))


def log_change(later: np.ndarray, earlier: np.ndarray) -> np.ndarray:
    """log((later + 0.5) / (earlier + 0.5)), so that a sheet without waters has a finite change."""
    return np.log((np.asarray(later, float) + 0.5) / (np.asarray(earlier, float) + 0.5))


def rank_correlation(x: np.ndarray, y: np.ndarray) -> Measure:
    """Spearman correlation between two values per sheet, as a measure over drawn sheets.

    Ranks are taken within each draw, with ties given their mean rank. A draw in which either value
    is constant has no correlation and gives 0.
    """

    def measure(draws: np.ndarray) -> np.ndarray:
        a, b = (rankdata(np.asarray(v, float)[draws], axis=1) for v in (x, y))
        a, b = (r - r.mean(axis=1, keepdims=True) for r in (a, b))
        norm = np.sqrt((a**2).sum(axis=1) * (b**2).sum(axis=1))
        return np.divide((a * b).sum(axis=1), norm, out=np.zeros(len(norm)), where=norm > 0)

    return measure


def change_from_training_folds(earlier: np.ndarray, later: np.ndarray, fold: np.ndarray) -> float:
    """The total change when each held-out sheet gets the average change of the other folds.

    Args:
        earlier: The report's points per sheet in the first period.
        later: The same in the later period.
        fold: Fold number per sheet.

    Returns:
        The change of the summed count, such as -0.4 for a fall of 40 %.
    """
    expected = sum(
        earlier[fold == k].sum() * later[fold != k].sum() / earlier[fold != k].sum() for k in np.unique(fold).tolist()
    )
    return float(expected / earlier.sum() - 1)


def period_runs(model_dir: Path, base: dict, seed: int, periods: Sequence[str]) -> list[dict]:
    """The run.json of the four finished folds of model C with one seed.

    Args:
        model_dir: Directory of the model's runs, such as out/model3/C.
        base: The configuration of protocol 2, with the folds and the training settings.
        seed: Training seed.
        periods: The periods that the model is trained on.

    Raises:
        SystemExit: If a fold is unfinished, or its run does not follow the configuration.
    """
    runs = []
    for k, held_out in enumerate(base["split"]["development_folds"], start=1):
        path = model_dir / str(seed) / f"fold{k}" / "run.json"
        if not path.exists():
            raise SystemExit(f"{path.parent.as_posix()} is not finished")
        run = json.loads(path.read_text(encoding="utf-8"))
        wanted = {"model": model_dir.name, "fold": k, "seed": seed, "smoke_test": False, "held_out_sheets": held_out}
        wanted |= {name: base[name] for name in ("epochs", "samples_per_epoch")}
        wrong = [name for name, value in wanted.items() if run.get(name) != value]
        if wrong or list(run["train_photographs"]) != list(periods):
            raise SystemExit(f"{path.as_posix()} does not follow the configuration: {wrong or 'periods'}")
        trained_on = set(run["train_sheets"]).union(*run["train_photographs"].values())
        if trained_on & set(held_out):
            raise SystemExit(f"{path.parent.as_posix()} was trained on {sorted(trained_on & set(held_out))}")
        runs.append(run)
    return runs


def period_counts(rows: list[dict], model: str, seed: int, period: str) -> PeriodCounts:
    """One model, seed and period over the sheets that have the period's photograph."""
    found = [row["scored"][model, seed, period] for row in rows if (model, seed, period) in row["scored"]]
    return PeriodCounts(
        detections=np.array([detections for detections, _ in found]),
        references=np.array([matched.shape[1] for _, matched in found]),
        matched=np.array([matched.sum(axis=1) for _, matched in found]),
    )


def group_recall(rows: list[dict], model: str, chosen: dict[int, int], period: str, groups: list[np.ndarray]) -> dict:
    """Pooled recall in one group of points: the points, and the mean over the seeds.

    Args:
        rows: The entries of the sheets that have the period's photograph.
        model: A or C.
        chosen: Index of the threshold per seed.
        period: The photograph and the points.
        groups: Per sheet, which of the points belong to the group.
    """
    n = sum(int(g.sum()) for g in groups)
    hits = [
        sum(int(row["scored"][model, seed, period][1][i][g].sum()) for row, g in zip(rows, groups, strict=True))
        for seed, i in chosen.items()
    ]
    return {"points": n, "recall": float(np.mean(hits) / n) if n else None}


def model_results(model: str, rows: list[dict], cfg: dict, base: dict, draws: np.ndarray) -> tuple[dict, dict]:
    """Everything reported for one model.

    Args:
        model: A or C.
        rows: One entry per development sheet, as score_one_sheet in pipeline/24_compare_periods.py returns it.
        cfg: The configuration of protocol 3.
        base: The configuration of protocol 2.
        draws: Drawn sheets for the intervals.

    Returns:
        The results by name, and what the comparison needs: per period, macro F1 per seed and the
        F1 of each sheet as a mean over the seeds.
    """
    thresholds, level = sorted(base["thresholds"]), cfg["bootstrap"]["interval"]
    counts = {(seed, p): period_counts(rows, model, seed, p) for seed in cfg["seeds"] for p in ("1940", "1980", "2000")}
    chosen = {seed: common_threshold([counts[seed, p] for p in cfg["threshold_periods"]]) for seed in cfg["seeds"]}

    def at(seed: int, period: str, shift: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c, i = counts[seed, period], chosen[seed] + shift
        return c.detections[:, i], c.references, c.matched[:, i]

    periods, f1 = {}, {}
    for period in ("1940", "1980", "2000"):
        per_seed = {seed: at(seed, period) for seed in cfg["seeds"]}
        f1[period] = {seed: f1_from_counts(d, r, m) for seed, (d, r, m) in per_seed.items()}
        with_photo = [row for row in rows if period in row["forest"]]
        periods[period] = {
            "sheets": len(with_photo),
            "macro_f1": float(np.mean([v.mean() for v in f1[period].values()])),
            "macro_f1_per_seed": {str(seed): float(v.mean()) for seed, v in f1[period].items()},
            "precision": float(np.mean([m.sum() / max(d.sum(), 1) for d, _, m in per_seed.values()])),
            "recall": float(np.mean([m.sum() / r.sum() for _, r, m in per_seed.values()])),
            "detections_per_seed": {str(seed): int(d.sum()) for seed, (d, _, _) in per_seed.items()},
            "references": int(next(iter(per_seed.values()))[1].sum()),
            "matched_per_seed": {str(seed): int(m.sum()) for seed, (_, _, m) in per_seed.items()},
            "recall_by_forest": {
                name: group_recall(with_photo, model, chosen, period, [row["forest"][period] == name for row in with_photo])
                for name in FOREST_CLASSES
            },
            "per_sheet": {
                "references": next(iter(per_seed.values()))[1].tolist(),
                "detections": np.mean([d for d, _, _ in per_seed.values()], axis=0).tolist(),
                "matched": np.mean([m for _, _, m in per_seed.values()], axis=0).tolist(),
                "f1": np.mean(list(f1[period].values()), axis=0).tolist(),
            },
        }
    periods["1940"]["recall_surviving"] = group_recall(rows, model, chosen, "1940", [row["surviving"] for row in rows])
    periods["1940"]["recall_vanished"] = group_recall(rows, model, chosen, "1940", [~row["surviving"] for row in rows])

    def auc(period: str) -> Measure:
        terms = [np.array([row["auc"][model, seed][period] for row in rows]) for seed in cfg["seeds"]]
        return seed_mean([pooled_ratio(t) for t in terms])

    def pooled_change(seed: int, shift: int = 0) -> float:
        return float(at(seed, "2000", shift)[0].sum() / at(seed, "1940", shift)[0].sum() - 1)

    ratios = {seed: at(seed, "2000") + at(seed, "1940") for seed in cfg["seeds"]}
    recall_ratio = {s: (m.sum() / r.sum()) / (m0.sum() / r0.sum()) for s, (_, r, m, _, r0, m0) in ratios.items()}
    reported = log_change(counts[cfg["seeds"][0], "2000"].references, counts[cfg["seeds"][0], "1940"].references)
    per_sheet = {seed: log_change(at(seed, "2000")[0], at(seed, "1940")[0]) for seed in cfg["seeds"]}
    by_sheet = [rank_correlation(per_sheet[seed], reported) for seed in cfg["seeds"]]
    every = np.arange(len(rows))[None]
    change = {
        "auc_2000": estimate(auc("2000"), draws, level).model_dump(),
        "auc_1940": estimate(auc("1940"), draws, level).model_dump(),
        "auc_2000_minus_1940": estimate(lambda i: auc("2000")(i) - auc("1940")(i), draws, level).model_dump(),
        "recall_ratio_2000_to_1940": float(np.mean(list(recall_ratio.values()))),
        "recall_ratio_per_seed": {str(seed): float(v) for seed, v in recall_ratio.items()},
        "total_change": float(np.mean([pooled_change(seed) for seed in cfg["seeds"]])),
        "total_change_per_seed": {str(seed): pooled_change(seed) for seed in cfg["seeds"]},
        "total_change_at_neighbouring_thresholds": {
            str(seed): {
                str(thresholds[i]): pooled_change(seed, i - chosen[seed]) for i in neighbours(chosen[seed], len(thresholds))
            }
            for seed in cfg["seeds"]
        },
        "rank_correlation_of_change": estimate(seed_mean(by_sheet), draws, level).model_dump(),
        "rank_correlation_per_seed": {
            str(s): float(measure(every)[0]) for s, measure in zip(cfg["seeds"], by_sheet, strict=True)
        },
        "log_change_per_sheet": {str(seed): values.tolist() for seed, values in per_sheet.items()},
    }
    result = {
        "thresholds": {str(seed): thresholds[i] for seed, i in chosen.items()},
        "periods": periods,
        "change_since_1940s": change,
    }
    return result, {period: np.mean(list(values.values()), axis=0) for period, values in f1.items()}


def final_run_directory(root: Path, model: str, seed: int, first_seed: int) -> Path:
    """Where step 06 or step 22 puts a final model.

    Args:
        root: out/model2 for model A, out/model3 for model C.
        model: A or C.
        seed: Training seed.
        first_seed: The seed of protocol 2, whose runs of A lie directly under the root.
    """
    if model == "C":
        return root / "C" / str(seed) / "final"
    return (root if seed == first_seed else root / "seeds" / str(seed)) / "A" / "final"


def final_model(run_dir: Path, model: str, base: dict, seed: int) -> Path:
    """The weights of a finished final model, after checking its run.json.

    Args:
        run_dir: Directory of the run, such as out/model3/C/20261211/final.
        model: A or C.
        base: The configuration of protocol 2, with the folds and the training settings.
        seed: Training seed.

    Raises:
        SystemExit: If the run is unfinished, does not follow the configuration, or was trained
            on other sheets than the development sheets.
    """
    path = run_dir / "run.json"
    if not path.exists():
        raise SystemExit(f"{run_dir.as_posix()} is not finished")
    run = json.loads(path.read_text(encoding="utf-8"))
    wanted = {"fold": "final", "seed": seed, "smoke_test": False}
    wanted |= {name: base[name] for name in ("epochs", "samples_per_epoch")}
    wrong = [name for name, value in wanted.items() if run.get(name) != value]
    if wrong or run.get("model", run.get("variant")) != model:
        raise SystemExit(f"{path.as_posix()} does not follow the configuration: {wrong or 'model'}")
    development = {code for fold in base["split"]["development_folds"] for code in fold}
    trained_on = set(run["train_sheets"]).union(*run.get("train_photographs", {}).values())
    if trained_on != development:
        raise SystemExit(
            f"{run_dir.as_posix()} was not trained on the development sheets: {sorted(trained_on ^ development)}"
        )
    return run_dir / "model.pt"
