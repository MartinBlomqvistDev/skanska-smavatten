"""Training of the centre-detection U-Net: chip sampling, folds, device choice and resumable runs."""

import json
import platform
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

from skanska_smavatten.model import CHIP, UNet, chip_bands, focal_loss, render_heatmap
from skanska_smavatten.sheets import SheetData


class ChipSampler:
    """Draws augmented training chips with heatmap targets and loss masks.

    Args:
        sheets: Training sheets.
        positive_share: Probability that a chip is centred near a reference point rather than
            at a random position inside a sheet's mask.
        jitter_px: Largest shift in pixels, per axis, of a chip centre from its reference point.
        rng: Random generator for every draw.
        relief: Per sheet, the relief band and its validity mask on the sheet's image grid, or
            None to train on the photo alone.

    Attributes:
        sheets: Training sheets.
        relief: As given.
        positive_share: As given.
        jitter: jitter_px as given.
        rng: Random generator for every draw.
        point_index: (sheet index, point index) for every reference point on every sheet.
        inside: Per sheet, a (k, 2) array of (row, col) positions on an 8-pixel grid where the
            mask is True, at least CHIP // 2 pixels from every image edge.
    """

    def __init__(
        self,
        sheets: list[SheetData],
        positive_share: float,
        jitter_px: int,
        rng: np.random.Generator,
        relief: list[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        if relief is not None and (
            len(relief) != len(sheets)
            or any(b.shape != s.image.shape or v.shape != s.image.shape for (b, v), s in zip(relief, sheets, strict=True))
        ):
            raise ValueError("relief needs one band and one mask per sheet, each of the sheet's image shape")
        self.sheets = sheets
        self.relief = relief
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

        Each input band is normalised on its own. The photo band is then scaled by a random
        factor in [0.8, 1.25) and shifted by a random amount in [-0.3, 0.3); the relief band is
        not. Every band, the target and the mask get the same random rotation by a multiple of
        90 degrees and, with probability one half, the same left-right flip.

        Returns:
            Three float32 arrays: the input bands, (bands, CHIP, CHIP), with the photo first;
            the heatmap target from the reference points within 20 pixels of the chip or inside
            it, (CHIP, CHIP); and the loss mask, 1 inside the sheet where there is a photo and 0
            elsewhere, (CHIP, CHIP).
        """
        i, r, c = self._centre()
        s = self.sheets[i]
        h, w = s.image.shape
        r0 = int(np.clip(r - CHIP // 2, 0, h - CHIP))
        c0 = int(np.clip(c - CHIP // 2, 0, w - CHIP))
        mask = s.mask[r0 : r0 + CHIP, c0 : c0 + CHIP].astype(np.float32)
        near = s.points[
            (s.points[:, 0] > r0 - 20)
            & (s.points[:, 0] < r0 + CHIP + 20)
            & (s.points[:, 1] > c0 - 20)
            & (s.points[:, 1] < c0 + CHIP + 20)
        ]
        heat = render_heatmap(near - np.array([r0, c0]), (CHIP, CHIP))
        x = chip_bands(s.image, None if self.relief is None else self.relief[i], r0, c0)
        x[0] = x[0] * self.rng.uniform(0.8, 1.25) + self.rng.uniform(-0.3, 0.3)  # contrast and brightness of the photo
        k = int(self.rng.integers(4))
        flip = bool(self.rng.integers(2))

        def orient(a: np.ndarray) -> np.ndarray:
            a = np.rot90(a, k, axes=(-2, -1))
            return np.ascontiguousarray(a[..., ::-1] if flip else a)

        return orient(x), orient(heat), orient(mask)

    def batch(self, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Draws n chips with sample and stacks them.

        Args:
            n: Number of chips.

        Returns:
            Input bands as a (n, bands, CHIP, CHIP) float32 tensor, then heatmap targets and
            loss masks, each a (n, 1, CHIP, CHIP) float32 tensor.
        """
        xs, ys, ms = zip(*(self.sample() for _ in range(n)), strict=True)
        return (
            torch.from_numpy(np.stack(xs)),
            torch.from_numpy(np.stack(ys)[:, None]),
            torch.from_numpy(np.stack(ms)[:, None]),
        )


def fold_sheets(folds: list[list[str]], held_out: int | None) -> tuple[list[str], list[str]]:
    """Training and held-out sheets for one fold of the cross-validation.

    Args:
        folds: Sheet codes per fold, as in development_folds of config/model_v2.yaml.
        held_out: Fold number from 1, or None to train on every fold and hold none out.

    Returns:
        The training sheets and the held-out sheets, each in configuration order.

    Raises:
        ValueError: If held_out is not None and not between 1 and the number of folds.
    """
    if held_out is not None and not 1 <= held_out <= len(folds):
        raise ValueError(f"fold must be between 1 and {len(folds)}, got {held_out}")
    train = [s for k, fold in enumerate(folds, start=1) if k != held_out for s in fold]
    test = [] if held_out is None else list(folds[held_out - 1])
    return train, test


def resolve_device(name: str) -> torch.device:
    """The torch device for a configured name, failing when it is not available here.

    Args:
        name: 'cpu' or 'mps'.

    Returns:
        The device.

    Raises:
        ValueError: If the name is neither, or names MPS on a machine without it.
    """
    if name == "cpu":
        return torch.device("cpu")
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("device 'mps' is not available on this machine; pass --device cpu")
        return torch.device("mps")
    raise ValueError(f"unknown device {name!r}; use 'cpu' or 'mps'")


def deadline(hhmm: str, now: datetime | None = None) -> datetime:
    """The next local time at hh:mm after now, today or tomorrow.

    Args:
        hhmm: Time of day such as '06:50'.
        now: Reference time; the current local time if None.

    Returns:
        A naive local datetime later than now.
    """
    now = now or datetime.now()
    hour, minute = (int(part) for part in hhmm.split(":"))
    at = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return at if at > now else at + timedelta(days=1)


def environment(device: torch.device) -> dict[str, str]:
    """The device and software versions of a run, for its log."""
    return {
        "device": device.type,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "machine": f"{platform.system()} {platform.machine()}",
    }


def train_run(
    sheets: list[SheetData],
    cfg: dict,
    device: torch.device,
    out: Path,
    epochs: int,
    samples_per_epoch: int,
    until: datetime | None = None,
    log: Callable[[str], None] = print,
    relief: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> UNet | None:
    """Trains one model for a fixed number of epochs and keeps the last one, resuming if stopped.

    The state after every epoch (network, optimiser, schedule, sampler generator and loss
    history) is written to out/checkpoint.pt. A run started again with the same out picks up
    after the last finished epoch and gives the same result as an unbroken run on the same
    device. When the run ends, the network goes to out/model.pt and out/checkpoint.pt is removed.

    Args:
        sheets: Training sheets.
        cfg: Model configuration with seed, base_width, batch_size, learning_rate,
            weight_decay, positive_share and jitter_px.
        device: Device to train on.
        out: Directory for the checkpoint, the model and history.json.
        epochs: Number of epochs.
        samples_per_epoch: Chips per epoch; the steps per epoch are this divided by batch_size.
        until: Local time after which no new epoch starts if the last epoch's duration says it
            would end later. None trains to the end.
        log: Receives one JSON line per epoch.
        relief: Per training sheet, the relief band and its validity mask on the sheet's image
            grid; the network then takes two input bands. None trains on the photo alone.

    Returns:
        The trained network in eval mode on device, or None if the run stopped at until.
    """
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    sampler = ChipSampler(sheets, cfg["positive_share"], cfg["jitter_px"], rng, relief)
    model = UNet(cfg["base_width"], bands=1 if relief is None else 2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    steps = samples_per_epoch // cfg["batch_size"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["learning_rate"], total_steps=epochs * steps)
    history: list[dict] = []
    checkpoint = out / "checkpoint.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimiser"])
        sched.load_state_dict(state["schedule"])
        rng.bit_generator.state = state["rng"]
        history = state["history"]
        log(json.dumps({"resumed_after_epoch": len(history)}))

    for epoch in range(len(history) + 1, epochs + 1):
        if until is not None and history and datetime.now().timestamp() + history[-1]["seconds"] > until.timestamp():
            log(json.dumps({"stopped_before_epoch": epoch, "until": until.isoformat(timespec="minutes")}))
            return None
        model.train()
        t0, losses = time.time(), []
        for _ in range(steps):
            x, y, m = (t.to(device) for t in sampler.batch(cfg["batch_size"]))
            loss = focal_loss(model(x), y, m)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "seconds": round(time.time() - t0)})
        log(json.dumps(history[-1]))
        state = {
            "model": model.state_dict(),
            "optimiser": opt.state_dict(),
            "schedule": sched.state_dict(),
            "rng": rng.bit_generator.state,
            "history": history,
        }
        torch.save(state, out / "checkpoint.tmp")
        (out / "checkpoint.tmp").replace(checkpoint)

    (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out / "model.pt")
    checkpoint.unlink(missing_ok=True)
    return model.eval()
