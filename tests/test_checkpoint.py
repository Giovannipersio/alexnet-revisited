"""Check that a checkpoint restores modules and random generators exactly."""

import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau

from checkpoint import load_checkpoint, restore_rng, rng_state, save_checkpoint


def _trained() -> tuple[nn.Linear, torch.optim.SGD, ReduceLROnPlateau]:
    model = nn.Linear(4, 3)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    scheduler = ReduceLROnPlateau(optimizer, mode="min")
    F.cross_entropy(model(torch.randn(8, 4)), torch.arange(8) % 3).backward()
    optimizer.step()
    scheduler.step(1.0)
    return model, optimizer, scheduler


def test_checkpoint_restores_modules(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model, optimizer, scheduler = _trained()
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "progress": {"epoch": 2, "rows": [{"epoch": 1, "lr": 0.01}]},
    }
    save_checkpoint(tmp_path / "last.pt", state)
    assert list(tmp_path.iterdir()) == [tmp_path / "last.pt"]
    loaded = load_checkpoint(tmp_path / "last.pt")
    torch.manual_seed(1)
    other_model, other_optimizer, other_scheduler = _trained()
    other_model.load_state_dict(loaded["model"])
    other_optimizer.load_state_dict(loaded["optimizer"])
    other_scheduler.load_state_dict(loaded["scheduler"])
    torch.testing.assert_close(other_model.state_dict(), model.state_dict())
    momentum = optimizer.state_dict()["state"]
    torch.testing.assert_close(other_optimizer.state_dict()["state"], momentum)
    assert other_scheduler.state_dict() == scheduler.state_dict()
    assert loaded["progress"] == state["progress"]


def test_checkpoint_restores_random_generators(tmp_path: Path) -> None:
    random.seed(5)
    torch.manual_seed(5)
    save_checkpoint(tmp_path / "rng.pt", {"rng": rng_state()})
    expected = (random.random(), torch.rand(3))
    cuda_expected = torch.rand(3, device="cuda") if torch.cuda.is_available() else None
    random.seed(6)
    torch.manual_seed(6)
    restore_rng(load_checkpoint(tmp_path / "rng.pt")["rng"])
    assert random.random() == expected[0]
    assert torch.equal(torch.rand(3), expected[1])
    if cuda_expected is not None:
        assert torch.equal(torch.rand(3, device="cuda"), cuda_expected)
