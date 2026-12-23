"""Measure training speed: data loader alone, GPU alone and both together."""

import argparse
import dataclasses
import logging
import time
from pathlib import Path

import torch
from torch import nn

from config import TrainingConfig, load_config
from data import Loaders, SeededSampler, build_loaders, to_input
from model import INPUT_SHAPE, AlexNet
from records import environment, git_state, write_json
from train import (
    REPO_ROOT,
    build_optimizer,
    cuda_device,
    synchronized_clock,
    train_step,
)

logger = logging.getLogger(__name__)


def loader_rate(
    loader: torch.utils.data.DataLoader,
    sampler: SeededSampler,
    *,
    warmup: int,
    batches: int,
) -> float:
    """Return the images per second a loader delivers after warm-up batches."""
    sampler.set_epoch(0)
    iterator = iter(loader)
    for _ in range(warmup):
        next(iterator)
    start = time.perf_counter()
    images = sum(len(next(iterator)[0]) for _ in range(batches))
    return images / (time.perf_counter() - start)


def gpu_rate(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    *,
    warmup: int,
    batches: int,
) -> float:
    """Return training images per second on a batch already on the GPU."""
    for _ in range(warmup):
        train_step(model, optimizer, inputs, labels)
    start = synchronized_clock(inputs.device)
    for _ in range(batches):
        train_step(model, optimizer, inputs, labels)
    return len(labels) * batches / (synchronized_clock(inputs.device) - start)


def end_to_end_rate(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loaders: Loaders,
    device: torch.device,
    *,
    warmup: int,
    batches: int,
) -> float:
    """Return training images per second with batches from the loader."""
    mean = loaders.mean.to(device)
    loaders.train_sampler.set_epoch(0)
    iterator = iter(loaders.train)

    def step() -> int:
        pixels, shifts, labels = next(iterator)
        inputs = to_input(pixels.to(device, non_blocking=True), shifts.to(device), mean)
        train_step(model, optimizer, inputs, labels.to(device, non_blocking=True))
        return len(labels)

    for _ in range(warmup):
        step()
    start = synchronized_clock(device)
    images = sum(step() for _ in range(batches))
    return images / (synchronized_clock(device) - start)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--workers", type=int, nargs="+", required=True)
    parser.add_argument("--warmup", type=int, required=True)
    parser.add_argument("--batches", type=int, required=True)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    config = load_config(args.config, TrainingConfig)
    device = cuda_device()
    counts = {"warmup": args.warmup, "batches": args.batches}
    loader = {}
    for workers in args.workers:
        changed = dataclasses.replace(
            config, loader=dataclasses.replace(config.loader, workers=workers)
        )
        loaders = build_loaders(changed)
        loader[workers] = loader_rate(loaders.train, loaders.train_sampler, **counts)
        logger.info("loader, %d workers: %.0f img/s", workers, loader[workers])
    model = AlexNet(
        num_classes=config.model.num_classes, dropout=config.model.dropout
    ).to(device)
    optimizer = build_optimizer(model, config.optimizer)
    batch = config.loader.batch_size
    pixels = torch.randint(
        0, 256, (batch, *INPUT_SHAPE), dtype=torch.uint8, device=device
    )
    inputs = pixels.float() - 128.0
    labels = torch.randint(0, config.model.num_classes, (batch,), device=device)
    gpu = {}
    for precision in ("tf32", "ieee"):
        torch.backends.cudnn.conv.fp32_precision = precision
        gpu[precision] = gpu_rate(model, optimizer, inputs, labels, **counts)
        logger.info(
            "GPU only, convolutions in %s: %.0f img/s", precision, gpu[precision]
        )
    torch.backends.cudnn.conv.fp32_precision = "tf32"
    end_to_end = end_to_end_rate(
        model, optimizer, build_loaders(config), device, **counts
    )
    logger.info("end to end, %d workers: %.0f img/s", config.loader.workers, end_to_end)
    record = {
        "config_file": args.config.as_posix(),
        "batch_size": batch,
        **counts,
        "loader_images_per_second": loader,
        "gpu_images_per_second": gpu,
        "end_to_end_images_per_second": {config.loader.workers: end_to_end},
        "git": git_state(REPO_ROOT),
        "environment": environment(),
    }
    out_dir = REPO_ROOT / "results" / "benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / f"{config.name}.json", record)


if __name__ == "__main__":
    main()
