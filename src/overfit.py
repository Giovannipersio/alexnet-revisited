"""Phase 2: memorize one fixed batch to validate data, model and optimizer."""

import argparse
import dataclasses
import functools
import itertools
import logging
import math
from datetime import UTC, datetime
from pathlib import Path

import torch
from torch import nn

from config import OverfitConfig, OverfitTrainConfig, load_config
from model import AlexNet
from prepare import channel_mean, read_class_names, read_samples
from records import environment, git_state, write_csv, write_json
from train import (
    MetricRow,
    build_optimizer,
    center_input,
    evaluate,
    run_steps,
    seed_everything,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
logger = logging.getLogger(__name__)


def load_batch(
    config: OverfitConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read the fixed batch: uint8 images, labels and their channel mean."""
    data = config.data
    names = read_class_names(data.root / data.classes_file)
    if len(names) != config.model.num_classes:
        raise ValueError(
            f"{data.classes_file} lists {len(names)} classes, "
            f"config expects {config.model.num_classes}"
        )
    images, labels = read_samples(
        data.root / data.train_file, data.num_images, list(names)
    )
    return images, labels, channel_mean(images)


def label_entropy(labels: torch.Tensor) -> float:
    """Return the entropy of the label distribution in nats."""
    # A network that ignores its input can at best reach this loss.
    probs = labels.bincount().double() / labels.numel()
    probs = probs[probs > 0]
    return float(-(probs * probs.log()).sum())


def train_and_log(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    config: OverfitTrainConfig,
    metrics_file: Path,
) -> list[MetricRow]:
    """Train on the same batch every step, rewriting the CSV at each evaluation."""
    evaluate_fn = functools.partial(evaluate, model, inputs, labels)
    lr = optimizer.param_groups[0]["lr"]
    rows = [MetricRow(0, lr, math.nan, *evaluate_fn(), 0.0)]
    batches = itertools.repeat((inputs, labels), config.steps)
    for row in run_steps(
        model, optimizer, batches, eval_every=config.eval_every, evaluate_fn=evaluate_fn
    ):
        rows.append(row)
        write_csv(metrics_file, rows)
        logger.info(
            "step %d: train loss %.4f, eval loss %.5f, top-1 %.3f",
            row.step,
            row.train_loss,
            row.eval_loss,
            row.eval_top1,
        )
    return rows


def summarize(
    rows: list[MetricRow], config: OverfitTrainConfig, *, batch_size: int
) -> dict[str, object]:
    """Report the overfit criterion and the training speed after warm-up."""
    met = [
        row.step
        for row in rows
        if row.eval_loss <= config.target_loss and row.eval_top1 >= config.target_top1
    ]
    # rows[0] is the untrained model; steps up to rows[1] include cuDNN warm-up.
    warm, last = rows[1], rows[-1]
    step_seconds = (last.train_seconds - warm.train_seconds) / (last.step - warm.step)
    return {
        "initial_eval_loss": rows[0].eval_loss,
        "final_eval_loss": last.eval_loss,
        "final_eval_top1": last.eval_top1,
        "first_step_meeting_criterion": met[0] if met else None,
        "criterion_met_at_end": last.step in met,
        "step_ms": 1000 * step_seconds,
        "images_per_second": batch_size / step_seconds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    config = load_config(args.config, OverfitConfig)
    if not torch.cuda.is_available():
        raise RuntimeError("the overfit run needs CUDA, which is not available")
    device = torch.device("cuda")
    out_dir = REPO_ROOT / config.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC).isoformat(timespec="seconds")
    git = git_state(REPO_ROOT)
    if git["dirty"]:
        logger.warning("tracked files differ from commit %s", git["commit"])
    seed_everything(config.seed)
    images, labels, mean = load_batch(config)
    inputs, labels = center_input(images, mean).to(device), labels.to(device)
    model = AlexNet(num_classes=config.model.num_classes, dropout=config.model.dropout)
    model = model.to(device)
    optimizer = build_optimizer(model, config.optimizer)
    torch.cuda.reset_peak_memory_stats(device)
    rows = train_and_log(
        model, optimizer, inputs, labels, config.train, out_dir / "metrics.csv"
    )
    record = {
        "started_utc": started,
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "config_file": args.config.as_posix(),
        "config": dataclasses.asdict(config),
        "git": git,
        "environment": environment(),
        "data": {
            "images": labels.numel(),
            "distinct_labels": labels.unique().numel(),
            "label_entropy_nats": label_entropy(labels.cpu()),
            "channel_mean": mean.tolist(),
        },
        "peak_memory_mib": {
            "allocated": torch.cuda.max_memory_allocated(device) / 2**20,
            "reserved": torch.cuda.max_memory_reserved(device) / 2**20,
        },
        "results": summarize(rows, config.train, batch_size=labels.numel()),
    }
    write_json(out_dir / "run.json", record)
    logger.info("results: %s", record["results"])


if __name__ == "__main__":
    main()
