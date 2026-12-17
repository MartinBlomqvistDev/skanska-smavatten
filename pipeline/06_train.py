"""Trains the centre-detection U-Net on the training sheets and scores every epoch on validation.

Each epoch writes a checkpoint and the validation F1 per threshold; the best epoch and threshold
by validation F1 are written to out/model/selection.json. The test sheets are never loaded.

Usage:
    python pipeline/06_train.py --config config/model.yaml
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from skanska_smavatten.model import (
    CHIP,
    UNet,
    find_peaks,
    focal_loss,
    match_count,
    normalise,
    predict_sheet,
    render_heatmap,
    scores,
)
from skanska_smavatten.sheets import SheetData, load_sheet


class ChipSampler:
    """Draws augmented training chips with heatmap targets and loss masks.

    Args:
        sheets: Training sheets.
        positive_share: Probability that a chip is centred near a reference point rather than
            at a random position inside a sheet's mask.
        jitter_px: Largest shift in pixels, per axis, of a chip centre from its reference point.
        rng: Random generator for every draw.

    Attributes:
        sheets: Training sheets.
        positive_share: As given.
        jitter: jitter_px as given.
        rng: Random generator for every draw.
        point_index: (sheet index, point index) for every reference point on every sheet.
        inside: Per sheet, a (k, 2) array of (row, col) positions on an 8-pixel grid where the
            mask is True, at least CHIP // 2 pixels from every image edge.
    """

    def __init__(self, sheets: list[SheetData], positive_share: float, jitter_px: int, rng: np.random.Generator) -> None:
        self.sheets = sheets
        self.positive_share = positive_share
        self.jitter = jitter_px
        self.rng = rng
        self.point_index = [(i, j) for i, s in enumerate(sheets) for j in range(len(s.points))]
        self.inside = [
            np.argwhere(s.mask[CHIP // 2 : -CHIP // 2 : 8, CHIP // 2 : -CHIP // 2 : 8]) * 8 + CHIP // 2 for s in sheets
        ]

    def _centre(self) -> tuple[int, int, int]:
        """Draws a chip centre as (sheet index, row, col), near a reference point or not."""
        if self.rng.random() < self.positive_share and self.point_index:
            i, j = self.point_index[self.rng.integers(len(self.point_index))]
            r, c = self.sheets[i].points[j] + self.rng.integers(-self.jitter, self.jitter + 1, 2)
            return i, int(r), int(c)
        i = int(self.rng.integers(len(self.sheets)))
        r, c = self.inside[i][self.rng.integers(len(self.inside[i]))]
        return i, int(r), int(c)

    def sample(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Draws one chip of CHIP x CHIP pixels, shifted where needed to stay inside the image.

        The image is normalised, then scaled by a random factor in [0.8, 1.25) and shifted by a
        random amount in [-0.3, 0.3). All three arrays get the same random rotation by a
        multiple of 90 degrees and, with probability one half, the same left-right flip.

        Returns:
            Three (CHIP, CHIP) float32 arrays: the image, the heatmap target from the reference
            points within 20 pixels of the chip or inside it, and the loss mask (1 inside the
            sheet where there is a photo, 0 elsewhere).
        """
        i, r, c = self._centre()
        s = self.sheets[i]
        h, w = s.image.shape
        r0 = int(np.clip(r - CHIP // 2, 0, h - CHIP))
        c0 = int(np.clip(c - CHIP // 2, 0, w - CHIP))
        img = s.image[r0 : r0 + CHIP, c0 : c0 + CHIP]
        mask = s.mask[r0 : r0 + CHIP, c0 : c0 + CHIP].astype(np.float32)
        near = s.points[
            (s.points[:, 0] > r0 - 20)
            & (s.points[:, 0] < r0 + CHIP + 20)
            & (s.points[:, 1] > c0 - 20)
            & (s.points[:, 1] < c0 + CHIP + 20)
        ]
        heat = render_heatmap(near - np.array([r0, c0]), (CHIP, CHIP))
        x = normalise(img)
        x = x * self.rng.uniform(0.8, 1.25) + self.rng.uniform(-0.3, 0.3)  # contrast and brightness
        k = int(self.rng.integers(4))
        flip = bool(self.rng.integers(2))
        out = []
        for a in (x, heat, mask):
            a = np.rot90(a, k)
            out.append(np.ascontiguousarray(a[:, ::-1] if flip else a))
        return out[0], out[1], out[2]

    def batch(self, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Draws n chips with sample and stacks them.

        Args:
            n: Number of chips.

        Returns:
            Images, heatmap targets and loss masks, each a (n, 1, CHIP, CHIP) float32 tensor.
        """
        xs, ys, ms = zip(*(self.sample() for _ in range(n)), strict=True)
        return (
            torch.from_numpy(np.stack(xs)[:, None]),
            torch.from_numpy(np.stack(ys)[:, None]),
            torch.from_numpy(np.stack(ms)[:, None]),
        )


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


def main() -> None:
    """Trains the model, writing a checkpoint and the validation scores after every epoch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/model.yaml"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--out", type=Path, default=Path("out/model"))
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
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


if __name__ == "__main__":
    main()
