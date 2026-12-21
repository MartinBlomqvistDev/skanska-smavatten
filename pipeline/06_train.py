"""Trains the centre-detection U-Net by protocol 1 or protocol 2, depending on the configuration.

Protocol 1 (config/model.yaml, docs/model_protocol.md) trains on the training sheets and
scores every epoch on the validation sheets. Each epoch writes a checkpoint and the validation
F1 per threshold; the best epoch and threshold by validation F1 are written to
out/model/selection.json.

Protocol 2 (config/model_v2.yaml, docs/model_protocol_v2.md) trains one cross-validation fold
per call, or the final model on all 23 development sheets. Every run trains for the configured
epochs and keeps the last one. A fold writes the heatmaps of its held-out sheets. Output goes
to out/model2/<variant>/fold<k>/ or out/model2/<variant>/final/. A run stopped at --until, or
killed, resumes after its last finished epoch when started again. Variant B adds the relief
band of each sheet from data/relief/ (pipeline/10_relief.py) as a second input band, and is
trained only when out/model2/gating_check.json (pipeline/11_gating_check.py) says the check
passed. With --seed, variant A is trained with another seed than the configuration's, and the
output goes to out/model2/seeds/<seed>/A/fold<k>/.

The test sheets are never loaded.

Usage:
    python pipeline/06_train.py --config config/model.yaml
    python pipeline/06_train.py --config config/model_v2.yaml --variant A --fold 1 --until 06:50
    python pipeline/06_train.py --config config/model_v2.yaml --variant B --fold 1
    python pipeline/06_train.py --config config/model_v2.yaml --fold 1 --epochs 1 --samples-per-epoch 64
    python pipeline/06_train.py --config config/model_v2.yaml --fold 1 --seed 20261212
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

from skanska_smavatten.crossval import seed_run
from skanska_smavatten.model import UNet, find_peaks, focal_loss, match_count, predict_sheet, scores
from skanska_smavatten.relief import load_relief
from skanska_smavatten.sheets import SheetData, load_sheet
from skanska_smavatten.training import ChipSampler, deadline, environment, fold_sheets, resolve_device, train_run


def validate(model: torch.nn.Module, sheets: list[SheetData], thresholds: list[float], radius_px: float) -> dict:
    """Pooled validation counts and F1 per threshold.

    Only reference points whose rounded pixel position, clipped to the image, lies inside the
    mask are counted.

    Args:
        model: Network to score.
        sheets: Validation sheets.
        thresholds: Peak thresholds to score, each passed to find_peaks.
        radius_px: Match radius in pixels. main passes match_radius_m from the config, which is
            the same number at 1 m per pixel.

    Returns:
        Dict keyed by str(threshold), each value holding detections, references and matched
        summed over the sheets, with the precision, recall and f1 that scores gives for them.
    """
    totals = {t: [0, 0, 0] for t in thresholds}
    for s in sheets:
        heat = predict_sheet(model, s)
        refs = s.points[
            s.mask[
                np.clip(s.points[:, 0].round().astype(int), 0, s.mask.shape[0] - 1),
                np.clip(s.points[:, 1].round().astype(int), 0, s.mask.shape[1] - 1),
            ]
        ]
        for t in thresholds:
            det = find_peaks(heat, s.mask, t)
            totals[t][0] += len(det)
            totals[t][1] += len(refs)
            totals[t][2] += match_count(det[:, :2], refs, radius_px)
    return {str(t): {"detections": d, "references": r, "matched": m, **scores(d, r, m)} for t, (d, r, m) in totals.items()}


def train_protocol1(cfg: dict, args: argparse.Namespace) -> None:
    """Protocol 1: trains on the training sheets and scores every epoch on the validation sheets."""
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])

    train = [load_sheet(args.prepared / f"{s}.npz") for s in cfg["split"]["train"]]
    val = [load_sheet(args.prepared / f"{s}.npz") for s in cfg["split"]["validation"]]
    sampler = ChipSampler(train, cfg["positive_share"], cfg["jitter_px"], rng)
    model = UNet(cfg["base_width"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    steps = cfg["samples_per_epoch"] // cfg["batch_size"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["learning_rate"], total_steps=cfg["epochs"] * steps)

    history = []
    best = {"f1": -1.0}
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        t0, losses = time.time(), []
        for _ in range(steps):
            x, y, m = sampler.batch(cfg["batch_size"])
            loss = focal_loss(model(x), y, m)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        torch.save(model.state_dict(), args.out / f"epoch_{epoch:02d}.pt")
        val_scores = validate(model, val, cfg["thresholds"], cfg["match_radius_m"])
        t_best, s_best = max(val_scores.items(), key=lambda kv: kv[1]["f1"])
        row = {
            "epoch": epoch,
            "loss": float(np.mean(losses)),
            "seconds": round(time.time() - t0),
            "best_threshold": float(t_best),
            **{k: s_best[k] for k in ("f1", "precision", "recall", "detections")},
        }
        history.append({**row, "validation": val_scores})
        print(json.dumps(row), flush=True)
        if s_best["f1"] > best["f1"]:
            best = {"epoch": epoch, "threshold": float(t_best), **s_best}
        (args.out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        (args.out / "selection.json").write_text(json.dumps(best, indent=2), encoding="utf-8")


def relief_bands(sheets: list[SheetData], relief_dir: Path, sigma_m: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """The relief band and its validity mask for each sheet, checked against the sheet's grid.

    Args:
        sheets: Prepared sheets.
        relief_dir: Directory with one <sheet>.npz per sheet from pipeline/10_relief.py.
        sigma_m: Smoothing sigma in metres that the configuration sets for the band.

    Returns:
        One (relief, valid) pair per sheet, in the order of sheets.

    Raises:
        SystemExit: If a band is missing, or was made for another sheet, grid or sigma.
    """
    bands = []
    for s in sheets:
        path = relief_dir / f"{s.sheet}.npz"
        if not path.exists():
            raise SystemExit(f"{path} is missing; run pipeline/10_relief.py first")
        r = load_relief(path)
        on_grid = r.relief.shape == r.valid.shape == s.image.shape and r.valid.dtype == bool
        if r.sheet != s.sheet or not on_grid or not r.transform.almost_equals(s.transform):
            raise SystemExit(f"{path} does not lie on the grid of data/prepared/{s.sheet}.npz; run step 10 again")
        if r.sigma_m != sigma_m:
            raise SystemExit(f"{path} was smoothed with sigma {r.sigma_m} m; the configuration sets {sigma_m} m")
        bands.append((r.relief, r.valid))
    return bands


def require_gating_check(path: Path) -> None:
    """Stops unless the gating check for variant B has been run and passed.

    Args:
        path: The gating_check.json that pipeline/11_gating_check.py writes.

    Raises:
        SystemExit: If the file is missing or records a failed check.
    """
    if not path.exists():
        raise SystemExit(f"{path} is missing; variant B is trained only after pipeline/11_gating_check.py passes")
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("passed") is not True:
        raise SystemExit(f"the gating check in {path} did not pass (AUC {result.get('auc')!r}); variant B is dropped")


def train_protocol2(cfg: dict, args: argparse.Namespace) -> int:
    """Protocol 2: one cross-validation fold, or the final model on every development sheet.

    A fold trains on the other folds for the configured epochs, keeps the last epoch, and
    writes the heatmap of every held-out sheet to heat/<sheet>.npz. run.json is written last
    and marks the run as finished; a finished run is not trained again.

    Returns:
        0 when the run is finished, 3 when it stopped at --until and can be started again.
    """
    bands = cfg["variants"][args.variant]["bands"]
    if bands not in (["photo"], ["photo", "relief"]):
        raise SystemExit(f"variant {args.variant} needs bands {bands}; only the photo and the relief band can be read")
    with_relief = bands == ["photo", "relief"]
    if with_relief:
        require_gating_check(args.out / "gating_check.json")
    held_out = None if args.fold == "final" else int(args.fold)
    train_codes, held_codes = fold_sheets(cfg["split"]["development_folds"], held_out)
    smoke = args.epochs is not None or args.samples_per_epoch is not None
    epochs = args.epochs or cfg["epochs"]
    samples = args.samples_per_epoch or cfg["samples_per_epoch"]
    out = args.out / ("smoke" if smoke else "") / args.variant / (f"fold{args.fold}" if held_out else "final")
    if (out / "run.json").exists():
        print(f"{out} is finished; delete run.json to train it again")
        return 0
    device = resolve_device(args.device or cfg["device"])
    started = datetime.now().isoformat(timespec="seconds")
    train = [load_sheet(args.prepared / f"{s}.npz") for s in train_codes]
    sigma_m = float(cfg["relief"]["smoothing_sigma_m"]) if with_relief else 0.0
    relief = relief_bands(train, args.relief, sigma_m) if with_relief else None
    until = deadline(args.until) if args.until else None
    model = train_run(train, cfg, device, out, epochs, samples, until, relief=relief)
    if model is None:
        return 3
    (out / "heat").mkdir(exist_ok=True)
    for code in held_codes:
        sheet = load_sheet(args.prepared / f"{code}.npz")
        band = relief_bands([sheet], args.relief, sigma_m)[0] if with_relief else None
        heat = predict_sheet(model, sheet, relief=band)
        np.savez_compressed(out / "heat" / f"{code}.npz", heat=heat.astype(np.float16))
    run = {
        "variant": args.variant,
        "bands": bands,
        "fold": args.fold,
        "train_sheets": train_codes,
        "held_out_sheets": held_codes,
        "epochs": epochs,
        "samples_per_epoch": samples,
        "smoke_test": smoke,
        "seed": cfg["seed"],
        "config": args.config.as_posix(),
        "started": started,
        "finished": datetime.now().isoformat(timespec="seconds"),
        **environment(device),
    }
    (out / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    print(json.dumps({"finished": str(out)}))
    return 0


def main() -> None:
    """Trains by protocol 1 or 2, depending on the configuration given."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config/model.yaml"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--relief", type=Path, default=Path("data/relief"), help="relief bands, for variant B")
    parser.add_argument("--out", type=Path, help="output directory (default out/model, or out/model2 for protocol 2)")
    group = parser.add_argument_group("protocol 2 (config/model_v2.yaml)")
    group.add_argument("--variant", choices=["A", "B"], default="A")
    group.add_argument("--fold", choices=["1", "2", "3", "4", "final"], help="fold to hold out, or final")
    group.add_argument("--device", choices=["cpu", "mps"], help="overrides the device in the configuration")
    group.add_argument("--until", metavar="HH:MM", help="start no epoch that would end after this local time")
    group.add_argument("--seed", type=int, help="another training seed, for variant A; written under seeds/<seed>/")
    group.add_argument("--epochs", type=int, help="short test run: fewer epochs, written under smoke/")
    group.add_argument("--samples-per-epoch", type=int, help="short test run: fewer chips per epoch")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if "development_folds" not in cfg["split"]:
        if args.seed is not None:
            parser.error("--seed is for protocol 2")
        args.out = args.out or Path("out/model")
        train_protocol1(cfg, args)
        return
    if args.fold is None:
        parser.error("protocol 2 needs --fold")
    args.out = args.out or Path("out/model2")
    if args.seed is not None:
        if args.variant != "A":
            parser.error("--seed is for variant A")
        try:
            cfg, args.out = seed_run(cfg, args.seed, args.out)
        except ValueError as err:
            parser.error(str(err))
    sys.exit(train_protocol2(cfg, args))


if __name__ == "__main__":
    main()
