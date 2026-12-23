"""Strict experiment configuration: every key is required and type-checked."""

import dataclasses
import typing
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True, slots=True)
class ModelConfig:
    num_classes: int
    dropout: float


@dataclass(frozen=True, slots=True)
class OptimizerConfig:
    lr: float
    momentum: float
    weight_decay: float
    decay_biases: bool


@dataclass(frozen=True, slots=True)
class OverfitDataConfig:
    root: Path
    classes_file: str
    train_file: str
    num_images: int


@dataclass(frozen=True, slots=True)
class OverfitTrainConfig:
    steps: int
    eval_every: int
    target_loss: float
    target_top1: float


@dataclass(frozen=True, slots=True)
class OverfitConfig:
    """Phase 2: memorize one fixed batch."""

    name: str
    seed: int
    output_dir: Path
    data: OverfitDataConfig
    model: ModelConfig
    optimizer: OptimizerConfig
    train: OverfitTrainConfig


@dataclass(frozen=True, slots=True)
class DatasetConfig:
    root: Path
    class_stride: int


@dataclass(frozen=True, slots=True)
class AugmentConfig:
    random_crop: bool
    flip: bool
    pca_std: float


@dataclass(frozen=True, slots=True)
class ScheduleConfig:
    factor: float
    patience: int
    threshold: float
    threshold_mode: str
    min_lr: float


@dataclass(frozen=True, slots=True)
class LoaderConfig:
    batch_size: int
    workers: int
    prefetch_factor: int


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Epoch training on the prepared dataset (phases 3 to 7)."""

    name: str
    seed: int
    epochs: int
    output_dir: Path
    checkpoint_dir: Path
    data: DatasetConfig
    augment: AugmentConfig
    model: ModelConfig
    optimizer: OptimizerConfig
    schedule: ScheduleConfig
    loader: LoaderConfig


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate keys instead of keeping the last."""

    def construct_mapping(
        self, node: yaml.MappingNode, deep: bool = False
    ) -> dict[object, object]:
        keys = [self.construct_object(key, deep=deep) for key, _ in node.value]
        repeated = sorted({str(key) for key in keys if keys.count(key) > 1})
        if repeated:
            raise ValueError(f"duplicate keys {repeated} at {node.start_mark}")
        return super().construct_mapping(node, deep=deep)


def load_config[T](path: Path, schema: type[T]) -> T:
    """Read a YAML config; missing or unknown keys raise, as do mistyped values."""
    with path.open(encoding="utf-8") as stream:
        values = yaml.load(stream, Loader=_UniqueKeyLoader)
    return _build(schema, values, path.name)


def _build[T](cls: type[T], values: object, where: str) -> T:
    if not isinstance(values, dict):
        raise TypeError(f"{where}: expected a mapping, got {values!r}")
    fields = typing.get_type_hints(cls)
    missing = sorted(fields.keys() - values.keys())
    unknown = sorted(map(str, values.keys() - fields.keys()))
    if missing or unknown:
        raise ValueError(f"{where}: missing keys {missing}, unknown keys {unknown}")
    kwargs = {
        name: _value(kind, values[name], f"{where}.{name}")
        for name, kind in fields.items()
    }
    return cls(**kwargs)


def _value(kind: type, value: object, where: str) -> object:
    if dataclasses.is_dataclass(kind):
        return _build(kind, value, where)
    # bool is a subclass of int, so isinstance alone would accept "steps: true".
    if isinstance(value, bool) != (kind is bool):
        raise TypeError(f"{where}: expected {kind.__name__}, got {value!r}")
    if kind is float and isinstance(value, int):
        return float(value)
    if kind is Path and isinstance(value, str):
        return Path(value)
    if not isinstance(value, kind):
        # PyYAML reads 5e-4 as a string: floats need a dot, as in 5.0e-4.
        raise TypeError(f"{where}: expected {kind.__name__}, got {value!r}")
    return value
