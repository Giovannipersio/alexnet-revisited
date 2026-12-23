"""Evaluate a checkpoint with the ten-patch test of section 4.1."""

import argparse
import dataclasses
import logging
from collections.abc import Iterable
from pathlib import Path

import torch
from torch import nn

from checkpoint import load_checkpoint
from config import TrainingConfig, load_config
from data import SeededSampler, build_loader, load_color_stats, make_dataset, ten_crop
from model import AlexNet
from records import environment, git_state, write_json
from train import REPO_ROOT, Scores, cuda_device

logger = logging.getLogger(__name__)


def ten_crop_scores(
    model: nn.Module,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    mean: torch.Tensor,
    device: torch.device,
) -> Scores:
    """Average the softmax over the ten patches of each image, then score it.

    Args:
        loader: Batches of (N, 10, 3, 224, 224) uint8 patches and (N,) labels.
    """
    model.eval()
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    top1 = torch.zeros((), dtype=torch.int64, device=device)
    top5 = torch.zeros((), dtype=torch.int64, device=device)
    count = 0
    with torch.inference_mode():
        for pixels, _, labels in loader:
            patches = pixels.to(device).flatten(0, 1).float() - mean.view(1, 3, 1, 1)
            labels = labels.to(device)
            logits = model(patches)
            probs = (
                logits.softmax(dim=1).view(len(labels), -1, logits.shape[1]).mean(dim=1)
            )
            # Clamp so that a zero probability gives a large finite loss, not inf.
            true = probs.gather(1, labels.unsqueeze(1)).clamp_min(
                torch.finfo(probs.dtype).tiny
            )
            loss_sum -= true.log().sum().double()
            hits = probs.topk(5, dim=1).indices == labels.unsqueeze(1)
            top1 += hits[:, 0].sum()
            top5 += hits.any(dim=1).sum()
            count += labels.numel()
    return Scores(
        loss_sum.item() / count, 1 - top1.item() / count, 1 - top5.item() / count, count
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", choices=["best", "last"], required=True)
    parser.add_argument(
        "--batch-size", type=int, required=True, help="images, not patches"
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    config = load_config(args.config, TrainingConfig)
    device = cuda_device()
    state = load_checkpoint(config.checkpoint_dir / f"{args.checkpoint}.pt")
    model = AlexNet(num_classes=config.model.num_classes, dropout=config.model.dropout)
    model.load_state_dict(state["model"])
    model = model.to(device)
    mean, _ = load_color_stats(config.data.root)
    dataset = make_dataset(
        config.data.root, "validation", config.data.class_stride, ten_crop
    )
    sampler = SeededSampler(len(dataset), seed=config.seed, shuffle=False)
    loader = build_loader(
        dataset,
        sampler,
        config.loader,
        batch_size=args.batch_size,
        drop_last=False,
        seed=config.seed,
    )
    scores = ten_crop_scores(model, loader, mean.to(device), device)
    if scores.count != len(dataset):
        raise RuntimeError(
            f"scored {scores.count} images, the split has {len(dataset)}"
        )
    epoch = state["progress"]["epoch"]
    record = {
        "checkpoint": args.checkpoint,
        "epoch": epoch,
        "ten_crop": dataclasses.asdict(scores),
        "center_crop": state["progress"]["rows"][epoch - 1],
        "git": git_state(REPO_ROOT),
        "environment": environment(),
    }
    out = REPO_ROOT / config.output_dir / f"ten_crop_{args.checkpoint}.json"
    write_json(out, record)
    logger.info("epoch %d, ten crops: %s", epoch, scores)


if __name__ == "__main__":
    main()
