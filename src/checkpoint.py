"""Save and restore training state: modules, progress and random generators."""

import random
from pathlib import Path
from typing import Any

import torch


def rng_state() -> dict[str, Any]:
    """Capture the Python, torch CPU and CUDA generator states."""
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    return {"python": random.getstate(), "torch": torch.get_rng_state(), "cuda": cuda}


def restore_rng(state: dict[str, Any]) -> None:
    """Restore generator states captured by rng_state."""
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    """Save a checkpoint through a temporary file and a rename."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_checkpoint(path: Path) -> dict[str, Any]:
    """Load a checkpoint on the CPU, accepting only tensors and primitive types."""
    return torch.load(path, map_location="cpu", weights_only=True)
