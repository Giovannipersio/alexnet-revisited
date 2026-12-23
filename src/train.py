"""Training: SGD steps, the phase 2 step loop and the epoch loop of phases 3-7."""

import argparse
import dataclasses
import logging
import math
import os
import random
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau

from checkpoint import load_checkpoint, restore_rng, rng_state, save_checkpoint
from config import OptimizerConfig, ScheduleConfig, TrainingConfig, load_config
from data import Loaders, build_loaders, to_input
from model import INPUT_SHAPE, AlexNet
from records import environment, git_state, to_primitives, write_csv, write_json

REPO_ROOT = Path(__file__).resolve().parent.parent
logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class MetricRow:
    """Metrics at one evaluation point; train_loss is the batch loss in train mode."""

    step: int
    lr: float
    train_loss: float
    eval_loss: float
    eval_top1: float
    train_seconds: float


def seed_everything(seed: int) -> None:
    """Seed the Python and torch (CPU and CUDA) generators."""
    # NumPy is not used by this code; seed it here if that changes.
    random.seed(seed)
    torch.manual_seed(seed)


def center_input(images: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
    """Crop the central 224x224 patch and subtract the channel mean.

    Args:
        images: (N, 3, H, W) uint8 images, pixels 0-255.
        mean: (3,) channel mean on the same 0-255 scale.

    Returns:
        (N, 3, 224, 224) float32 network input.
    """
    size = INPUT_SHAPE[-1]
    top = (images.shape[-2] - size) // 2
    left = (images.shape[-1] - size) // 2
    crop = images[..., top : top + size, left : left + size]
    return crop.float() - mean.float().view(1, -1, 1, 1)


def build_optimizer(model: nn.Module, config: OptimizerConfig) -> torch.optim.SGD:
    """Create SGD with weight decay on weights and, if configured, on biases."""
    named = list(model.named_parameters())
    weights = [param for name, param in named if not name.endswith("bias")]
    biases = [param for name, param in named if name.endswith("bias")]
    bias_decay = config.weight_decay if config.decay_biases else 0.0
    groups = [
        {"params": weights, "weight_decay": config.weight_decay},
        {"params": biases, "weight_decay": bias_decay},
    ]
    return torch.optim.SGD(groups, lr=config.lr, momentum=config.momentum)


def train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    inputs: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one SGD step in train mode; return the detached loss and logits."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(inputs)
    loss = F.cross_entropy(logits, labels)
    loss.backward()
    optimizer.step()
    return loss.detach(), logits.detach()


def evaluate(
    model: nn.Module, inputs: torch.Tensor, labels: torch.Tensor
) -> tuple[float, float]:
    """Return the mean loss and top-1 accuracy of one batch in eval mode."""
    model.eval()
    with torch.inference_mode():
        logits = model(inputs)
        loss_sum = F.cross_entropy(logits, labels, reduction="sum").item()
        correct = (logits.argmax(dim=1) == labels).sum().item()
    count = labels.numel()
    return loss_sum / count, correct / count


def run_steps(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    *,
    eval_every: int,
    evaluate_fn: Callable[[], tuple[float, float]],
) -> Iterator[MetricRow]:
    """Train on each batch in turn and yield metrics every eval_every steps."""
    seconds = 0.0
    for step, (inputs, labels) in enumerate(batches, start=1):
        start = synchronized_clock(inputs.device)
        loss, _ = train_step(model, optimizer, inputs, labels)
        seconds += synchronized_clock(inputs.device) - start
        if step % eval_every == 0:
            eval_loss, top1 = evaluate_fn()
            lr = optimizer.param_groups[0]["lr"]
            yield MetricRow(step, lr, loss.item(), eval_loss, top1, seconds)


def synchronized_clock(device: torch.device) -> float:
    """Return the time after all queued CUDA work on the device has finished."""
    # CUDA kernels run asynchronously: wait for them before reading the clock.
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


@dataclass(frozen=True, slots=True)
class Scores:
    """Mean loss and error rates (fractions) over the images of a split."""

    loss: float
    top1_error: float
    top5_error: float
    count: int


@dataclass(frozen=True, slots=True)
class EpochRow:
    """Metrics of one epoch; validation uses the center crop."""

    epoch: int
    lr: float
    train_loss: float
    train_top1_error: float
    val_loss: float
    val_top1_error: float
    val_top5_error: float
    train_images_per_second: float
    epoch_seconds: float


@dataclass(slots=True)
class Progress:
    """Training state that a checkpoint carries besides the modules."""

    epoch: int = 0
    lr_reductions: int = 0
    best_val_top1_error: float = math.inf
    best_epoch: int = 0
    rows: list[EpochRow] = field(default_factory=list)
    segments: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class Modules:
    """The objects whose state dicts make up a checkpoint."""

    model: nn.Module
    optimizer: torch.optim.SGD
    scheduler: ReduceLROnPlateau


def cuda_device() -> torch.device:
    """Return the CUDA device, or raise: training on the CPU is not supported."""
    if not torch.cuda.is_available():
        raise RuntimeError("training needs CUDA, which is not available")
    return torch.device("cuda")


def build_scheduler(
    optimizer: torch.optim.Optimizer, config: ScheduleConfig
) -> ReduceLROnPlateau:
    """Divide the LR when the validation error stalls; min_lr caps the reductions."""
    return ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config.factor,
        patience=config.patience,
        threshold=config.threshold,
        threshold_mode=config.threshold_mode,
        min_lr=config.min_lr,
    )


def train_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    mean: torch.Tensor,
    device: torch.device,
) -> tuple[Scores, float]:
    """Train for one pass over the loader; return train scores and seconds taken."""
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    wrong = torch.zeros((), dtype=torch.int64, device=device)
    count = 0
    start = synchronized_clock(device)
    for pixels, shifts, labels in loader:
        pixels, shifts = (
            pixels.to(device, non_blocking=True),
            shifts.to(device, non_blocking=True),
        )
        labels = labels.to(device, non_blocking=True)
        loss, logits = train_step(
            model, optimizer, to_input(pixels, shifts, mean), labels
        )
        loss_sum += loss.double() * labels.numel()
        wrong += (logits.argmax(dim=1) != labels).sum()
        count += labels.numel()
    seconds = synchronized_clock(device) - start
    return Scores(
        loss_sum.item() / count, wrong.item() / count, math.nan, count
    ), seconds


def validate(
    model: nn.Module,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    mean: torch.Tensor,
    device: torch.device,
) -> Scores:
    """Score a loader in eval mode: mean loss, top-1 and top-5 error."""
    model.eval()
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    top1 = torch.zeros((), dtype=torch.int64, device=device)
    top5 = torch.zeros((), dtype=torch.int64, device=device)
    count = 0
    with torch.inference_mode():
        for pixels, shifts, labels in loader:
            inputs = to_input(pixels.to(device), shifts.to(device), mean)
            labels = labels.to(device)
            logits = model(inputs)
            loss_sum += F.cross_entropy(logits, labels, reduction="sum").double()
            hits = logits.topk(5, dim=1).indices == labels.unsqueeze(1)
            top1 += hits[:, 0].sum()
            top5 += hits.any(dim=1).sum()
            count += labels.numel()
    return Scores(
        loss_sum.item() / count, 1 - top1.item() / count, 1 - top5.item() / count, count
    )


def run_epoch(
    epoch: int,
    modules: Modules,
    loaders: Loaders,
    mean: torch.Tensor,
    device: torch.device,
) -> EpochRow:
    """Train one epoch, then validate on the center crop."""
    start = time.perf_counter()
    lr = modules.optimizer.param_groups[0]["lr"]
    loaders.train_sampler.set_epoch(epoch)
    train, seconds = train_epoch(
        modules.model, modules.optimizer, loaders.train, mean, device
    )
    val = validate(modules.model, loaders.val, mean, device)
    expected = len(loaders.val.dataset)
    if val.count != expected:
        raise RuntimeError(f"validated {val.count} images, the split has {expected}")
    return EpochRow(
        epoch,
        lr,
        train.loss,
        train.top1_error,
        val.loss,
        val.top1_error,
        val.top5_error,
        train.count / seconds,
        time.perf_counter() - start,
    )


def check_same_config(stored: dict[str, Any], current: dict[str, Any]) -> None:
    """Raise ValueError if a checkpoint was written under a different config."""
    changed = sorted(
        key
        for key in stored.keys() | current.keys()
        if stored.get(key) != current.get(key)
    )
    if changed:
        raise ValueError(f"checkpoint config differs from the current one in {changed}")


def resume(config: TrainingConfig, modules: Modules) -> Progress:
    """Restore modules, progress and generator states from the last checkpoint."""
    state = load_checkpoint(config.checkpoint_dir / "last.pt")
    check_same_config(state["config"], to_primitives(config))
    modules.model.load_state_dict(state["model"])
    modules.optimizer.load_state_dict(state["optimizer"])
    modules.scheduler.load_state_dict(state["scheduler"])
    restore_rng(state["rng"])
    saved = state["progress"]
    rows = [EpochRow(**row) for row in saved["rows"]]
    return Progress(
        saved["epoch"],
        saved["lr_reductions"],
        saved["best_val_top1_error"],
        saved["best_epoch"],
        rows,
        saved["segments"],
    )


def save_state(
    config: TrainingConfig, modules: Modules, progress: Progress, *, best: bool
) -> None:
    """Write last.pt, and best.pt when the validation error improved."""
    state = {
        "model": modules.model.state_dict(),
        "optimizer": modules.optimizer.state_dict(),
        "scheduler": modules.scheduler.state_dict(),
        "progress": dataclasses.asdict(progress),
        "config": to_primitives(config),
        "rng": rng_state(),
    }
    save_checkpoint(config.checkpoint_dir / "last.pt", state)
    if best:
        save_checkpoint(config.checkpoint_dir / "best.pt", state)


def write_records(config: TrainingConfig, progress: Progress, out_dir: Path) -> None:
    """Rewrite the metrics CSV and the run record after an epoch."""
    write_csv(out_dir / "metrics.csv", progress.rows)
    record = {
        "config": to_primitives(config),
        "segments": progress.segments,
        "environment": environment(),
        "epochs_done": progress.epoch,
        "lr_reductions": progress.lr_reductions,
        "best_epoch": progress.best_epoch,
        "best": dataclasses.asdict(progress.rows[progress.best_epoch - 1]),
        "peak_memory_mib": torch.cuda.max_memory_allocated() / 2**20,
    }
    write_json(out_dir / "run.json", record)


def train_epochs(
    config: TrainingConfig,
    modules: Modules,
    loaders: Loaders,
    progress: Progress,
    device: torch.device,
) -> None:
    """Run the remaining epochs, checkpointing and recording after each one."""
    out_dir = REPO_ROOT / config.output_dir
    mean = loaders.mean.to(device)
    for epoch in range(progress.epoch + 1, config.epochs + 1):
        row = run_epoch(epoch, modules, loaders, mean, device)
        modules.scheduler.step(row.val_top1_error)
        if modules.optimizer.param_groups[0]["lr"] < row.lr:
            progress.lr_reductions += 1
        best = row.val_top1_error < progress.best_val_top1_error
        if best:
            progress.best_val_top1_error, progress.best_epoch = (
                row.val_top1_error,
                epoch,
            )
        progress.epoch = epoch
        progress.rows.append(row)
        save_state(config, modules, progress, best=best)
        write_records(config, progress, out_dir)
        logger.info(
            "epoch %d: train loss %.4f, val loss %.4f, val top-1 error %.4f, "
            "top-5 error %.4f, %.0f img/s, %.0f s",
            epoch,
            row.train_loss,
            row.val_loss,
            row.val_top1_error,
            row.val_top5_error,
            row.train_images_per_second,
            row.epoch_seconds,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train AlexNet for the epochs of a config."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="continue from last.pt")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    config = load_config(args.config, TrainingConfig)
    device = cuda_device()
    (REPO_ROOT / config.output_dir).mkdir(parents=True, exist_ok=True)
    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(config.seed)
    loaders = build_loaders(config)
    model = AlexNet(num_classes=config.model.num_classes, dropout=config.model.dropout)
    model = model.to(device)
    optimizer = build_optimizer(model, config.optimizer)
    modules = Modules(model, optimizer, build_scheduler(optimizer, config.schedule))
    progress = resume(config, modules) if args.resume else Progress()
    started = datetime.now(UTC).isoformat(timespec="seconds")
    segment = {
        "started_utc": started,
        "start_epoch": progress.epoch + 1,
        "git": git_state(REPO_ROOT),
    }
    progress.segments.append(segment)
    logger.info(
        "pid %d: epochs %d to %d", os.getpid(), progress.epoch + 1, config.epochs
    )
    train_epochs(config, modules, loaders, progress, device)


if __name__ == "__main__":
    main()
