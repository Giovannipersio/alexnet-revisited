"""Check that configs load strictly, with no implicit defaults."""

from pathlib import Path

import pytest

from config import OverfitConfig, TrainingConfig, load_config

REPO_ROOT = Path(__file__).resolve().parent.parent
VALID = """name: test
seed: 0
output_dir: results/test
data:
  root: D:/imagenet-1k
  classes_file: classes.py
  train_file: data/train.parquet
  num_images: 4
model:
  num_classes: 1000
  dropout: 0.5
optimizer:
  lr: 0.01
  momentum: 0.9
  weight_decay: 0.0005
  decay_biases: false
train:
  steps: 10
  eval_every: 5
  target_loss: 0.01
  target_top1: 1
"""


def _load(tmp_path: Path, text: str) -> OverfitConfig:
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return load_config(path, OverfitConfig)


def test_load_config_builds_typed_values(tmp_path: Path) -> None:
    config = _load(tmp_path, VALID)
    assert config.data.root == Path("D:/imagenet-1k")
    assert config.output_dir == Path("results/test")
    assert config.optimizer.weight_decay == pytest.approx(5e-4)
    assert config.optimizer.decay_biases is False
    assert isinstance(config.train.target_top1, float)


@pytest.mark.parametrize(
    ("old", "new", "error", "message"),
    [
        ("  dropout: 0.5\n", "", ValueError, r"missing keys \['dropout'\]"),
        (
            "  dropout: 0.5\n",
            "  dropout: 0.5\n  dropuot: 0.5\n",
            ValueError,
            r"unknown keys \['dropuot'\]",
        ),
        ("seed: 0", "seed: 0\nseed: 1", ValueError, "duplicate keys"),
        ("weight_decay: 0.0005", "weight_decay: 5e-4", TypeError, "expected float"),
        ("steps: 10", "steps: true", TypeError, "steps: expected int"),
        ("decay_biases: false", "decay_biases: 0", TypeError, "expected bool"),
        (
            "model:\n  num_classes: 1000\n  dropout: 0.5\n",
            "model: 3\n",
            TypeError,
            "model: expected a mapping",
        ),
    ],
)
def test_load_config_rejects(
    tmp_path: Path, old: str, new: str, error: type[Exception], message: str
) -> None:
    assert VALID.count(old) == 1
    with pytest.raises(error, match=message):
        _load(tmp_path, VALID.replace(old, new))


def test_overfit_config_keeps_the_baseline() -> None:
    config = load_config(REPO_ROOT / "configs" / "overfit.yaml", OverfitConfig)
    assert config.data.num_images == 128
    assert config.model.dropout == pytest.approx(0.5)
    assert config.optimizer.lr == pytest.approx(0.01)
    assert config.optimizer.momentum == pytest.approx(0.9)
    assert config.optimizer.weight_decay == pytest.approx(5e-4)


def test_subset100_config_keeps_the_baseline() -> None:
    config = load_config(REPO_ROOT / "configs" / "subset100.yaml", TrainingConfig)
    assert config.data.class_stride == 10
    assert config.model.num_classes == 100
    assert config.model.dropout == pytest.approx(0.5)
    assert config.loader.batch_size == 128
    assert config.optimizer.lr == pytest.approx(0.01)
    assert config.optimizer.momentum == pytest.approx(0.9)
    assert config.optimizer.weight_decay == pytest.approx(5e-4)
    assert config.augment.random_crop
    assert config.augment.flip
    assert config.augment.pca_std == pytest.approx(0.1)
    assert config.schedule.factor == pytest.approx(0.1)
