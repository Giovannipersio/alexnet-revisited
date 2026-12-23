"""Run records: commit, environment, and CSV and JSON files written atomically."""

import csv
import dataclasses
import json
import platform
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torchvision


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


def write_csv(path: Path, rows: Sequence[Any]) -> None:
    """Write dataclass rows to CSV through a temporary file and a rename."""
    if not rows:
        raise ValueError(f"no rows to write to {path.name}")
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(field.name for field in dataclasses.fields(rows[0]))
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


def to_primitives(value: Any) -> dict[str, Any]:
    """Convert a dataclass, paths included, into JSON-compatible dicts and scalars."""
    return json.loads(json.dumps(dataclasses.asdict(value), default=_json_value))
