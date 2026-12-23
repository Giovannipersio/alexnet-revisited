"""Training pieces shared by the experiments: inputs, SGD steps and run records."""

import csv
import dataclasses
import json
import platform
import random
import subprocess
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import torchvision
from torch import nn
from torch.nn import functional as F

from config import OptimizerConfig
from model import INPUT_SHAPE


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
) -> torch.Tensor:
    """Run one SGD step in train mode and return the detached batch loss."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(inputs), labels)
    loss.backward()
    optimizer.step()
    return loss.detach()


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
        start = _synchronized_clock(inputs.device)
        loss = train_step(model, optimizer, inputs, labels)
        seconds += _synchronized_clock(inputs.device) - start
        if step % eval_every == 0:
            eval_loss, top1 = evaluate_fn()
            lr = optimizer.param_groups[0]["lr"]
            yield MetricRow(step, lr, loss.item(), eval_loss, top1, seconds)


def _synchronized_clock(device: torch.device) -> float:
    # CUDA kernels run asynchronously: wait for them before reading the clock.
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def git_state(repo: Path) -> dict[str, object]:
    """Return the commit hash and whether tracked files differ from it."""
    commit = _git(repo, "rev-parse", "HEAD")
    changes = _git(repo, "status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "dirty": bool(changes)}


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, encoding="utf-8"
    )
    return result.stdout.strip()


def environment() -> dict[str, object]:
    """Describe the software, GPU and numeric flags that can change results."""
    cudnn = torch.backends.cudnn
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda": torch.version.cuda,
        "cudnn": cudnn.version(),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "fp32_precision": {
            "generic": torch.backends.fp32_precision,
            "cuda_matmul": torch.backends.cuda.matmul.fp32_precision,
            "cudnn": cudnn.fp32_precision,
            "cudnn_conv": cudnn.conv.fp32_precision,
        },
        "cudnn_benchmark": cudnn.benchmark,
        "cudnn_deterministic": cudnn.deterministic,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "amp": False,
    }


def write_csv(path: Path, rows: Sequence[MetricRow]) -> None:
    """Write metric rows to CSV through a temporary file and a rename."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(field.name for field in dataclasses.fields(MetricRow))
        writer.writerows(dataclasses.astuple(row) for row in rows)
    tmp.replace(path)


def write_json(path: Path, record: dict[str, object]) -> None:
    """Write a run record as JSON through a temporary file and a rename."""
    tmp = path.with_name(path.name + ".tmp")
    text = json.dumps(record, indent=2, default=_json_value)
    tmp.write_text(text + "\n", encoding="utf-8")
    tmp.replace(path)


def _json_value(value: object) -> str:
    if isinstance(value, Path):
        return value.as_posix()
    raise TypeError(f"cannot write {type(value).__name__} to JSON: {value!r}")
