"""Trains model C of protocol 3 on photographs from the 1940s, 1985 and 1998 to 2002.

Each call trains one cross-validation fold, or the final model on all 23 development sheets,
with one of the protocol's seeds (docs/model_protocol_v3.md, config/model_v3.yaml). The network,
the training settings and the folds are those of protocol 2. All photographs of a held-out sheet
are held out, whatever their period. Model A, trained on the 1940s photographs alone, comes from
pipeline/06_train.py.

Output goes to out/model3/C/<seed>/fold<k>/ or out/model3/C/<seed>/final/: the network, the loss
history, the heatmaps of the held-out photographs in heat/<period>/<sheet>.npz, and run.json,
which is written last and marks the run as finished. The final model holds no sheet out, so it
has no heatmaps. A run stopped at --until, or killed, resumes after its last finished epoch when
started again.

The test sheets are never loaded.

Usage:
    python pipeline/22_train_periods.py --fold 1 --seed 20261211 --until 06:50
    python pipeline/22_train_periods.py --fold final --seed 20261211 --until 06:50
    python pipeline/22_train_periods.py --fold 1 --seed 20261211 --epochs 1 --samples-per-epoch 64
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from skanska_smavatten.model import predict_sheet
from skanska_smavatten.periods import Photographs
from skanska_smavatten.training import deadline, environment, fold_sheets, resolve_device, train_run

MODEL = "C"


def main() -> int:
    """Trains one fold and predicts its held-out photographs, or trains the final model.

    Returns:
        0 when the run is finished, 3 when it stopped at --until and can be started again.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config/model_v3.yaml"))
    parser.add_argument("--fold", choices=["1", "2", "3", "4", "final"], required=True, help="fold to hold out, or final")
    parser.add_argument("--seed", type=int, required=True, help="one of the seeds in the configuration")
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--later", type=Path, default=Path("data/later_photos"))
    parser.add_argument("--out", type=Path, default=Path("out/model3"))
    parser.add_argument("--device", choices=["cpu", "mps"], help="overrides the device in the configuration")
    parser.add_argument("--until", metavar="HH:MM", help="start no epoch that would end after this local time")
    parser.add_argument("--epochs", type=int, help="short test run: fewer epochs, written under smoke/")
    parser.add_argument("--samples-per-epoch", type=int, help="short test run: fewer chips per epoch")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.seed not in cfg["seeds"]:
        parser.error(f"--seed must be one of {cfg['seeds']}")
    base = yaml.safe_load(Path(cfg["base_config"]).read_text(encoding="utf-8")) | {"seed": args.seed}
    later_settings = yaml.safe_load(Path(cfg["later_photos_config"]).read_text(encoding="utf-8"))
    photographs = Photographs(args.prepared, args.later, later_settings)
    periods = cfg["models"][MODEL]["periods"]

    held_out_fold = None if args.fold == "final" else int(args.fold)
    smoke = args.epochs is not None or args.samples_per_epoch is not None
    epochs = args.epochs or base["epochs"]
    samples = args.samples_per_epoch or base["samples_per_epoch"]
    name = "final" if held_out_fold is None else f"fold{held_out_fold}"
    out = args.out / ("smoke" if smoke else "") / MODEL / str(args.seed) / name
    if (out / "run.json").exists():
        print(f"{out.as_posix()} is finished; delete run.json to train it again")
        return 0
    device = resolve_device(args.device or base["device"])
    until = deadline(args.until) if args.until else None
    started = datetime.now().isoformat(timespec="seconds")

    train_codes, held_codes = fold_sheets(base["split"]["development_folds"], held_out_fold)
    train = {period: photographs.sheets(period, train_codes) for period in periods}
    held_out = {period: photographs.sheets(period, held_codes) for period in periods}
    sheets = [photographs.load(period, code) for period in periods for code in train[period]]
    model = train_run(sheets, base, device, out, epochs, samples, until)
    if model is None:
        return 3
    for period, codes in held_out.items():
        (out / "heat" / period).mkdir(parents=True, exist_ok=True)
        for code in codes:
            heat = predict_sheet(model, photographs.load(period, code))
            np.savez_compressed(out / "heat" / period / f"{code}.npz", heat=heat.astype(np.float16))
    run = {
        "model": MODEL,
        "bands": ["photo"],
        "fold": held_out_fold or "final",
        "train_sheets": train_codes,
        "held_out_sheets": held_codes,
        "train_photographs": train,
        "held_out_photographs": held_out,
        "epochs": epochs,
        "samples_per_epoch": samples,
        "smoke_test": smoke,
        "seed": args.seed,
        "config": args.config.as_posix(),
        "started": started,
        "finished": datetime.now().isoformat(timespec="seconds"),
        **environment(device),
    }
    (out / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    print(json.dumps({"finished": out.as_posix()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
