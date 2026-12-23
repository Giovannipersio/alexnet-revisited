"""Read the prepared 256x256 JPEG dataset and apply the paper's augmentation."""

import io
import json
import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision.transforms.v2 import functional as TF

from config import AugmentConfig, LoaderConfig, TrainingConfig
from model import INPUT_SHAPE

CROP = INPUT_SHAPE[-1]
type Transform = Callable[
    [torch.Tensor, torch.Generator], tuple[torch.Tensor, torch.Tensor]
]


@dataclass(frozen=True, slots=True)
class Split:
    """Index of a prepared split; the JPEG bytes stay in the blob on disk."""

    blob: Path
    offsets: torch.Tensor
    sizes: torch.Tensor
    labels: torch.Tensor


@dataclass(frozen=True, slots=True)
class ColorPCA:
    """Principal components of RGB pixel values on the 0-1 scale (section 4.1)."""

    eigenvalues: torch.Tensor  # (3,), decreasing
    eigenvectors: torch.Tensor  # (3, 3), one component per column


def load_split(root: Path, name: str) -> Split:
    """Load the offsets, sizes and labels of a prepared split."""
    index = torch.load(root / f"{name}_index.pt", weights_only=True)
    return Split(
        root / f"{name}.bin", index["offsets"], index["sizes"], index["labels"]
    )


def load_color_stats(root: Path) -> tuple[torch.Tensor, ColorPCA]:
    """Return the training-set channel mean (0-255 scale) and color PCA."""
    stats = json.loads((root / "stats.json").read_text(encoding="utf-8"))["train"]
    mean = torch.tensor(stats["mean"], dtype=torch.float32)
    eigenvalues = torch.tensor(stats["eigenvalues_01"], dtype=torch.float32)
    eigenvectors = torch.tensor(stats["eigenvectors"], dtype=torch.float32)
    return mean, ColorPCA(eigenvalues, eigenvectors)


def select_classes(
    labels: torch.Tensor, stride: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep every stride-th class; return the kept positions and labels from 0."""
    positions = (labels % stride == 0).nonzero().squeeze(1)
    return positions, labels[positions] // stride


def pca_shift(pca: ColorPCA, alphas: torch.Tensor) -> torch.Tensor:
    """Return the RGB shift [p1 p2 p3][a1 l1, a2 l2, a3 l3]^T on the 0-255 scale."""
    # Eigenvalues of 0-1 pixels. Those of 0-255 pixels, a literal reading of
    # section 4.1, would shift colors by hundreds of levels.
    return 255.0 * pca.eigenvectors @ (alphas * pca.eigenvalues)


def to_input(
    pixels: torch.Tensor, shifts: torch.Tensor, mean: torch.Tensor
) -> torch.Tensor:
    """Turn uint8 crops into network input.

    Args:
        pixels: (N, 3, H, W) uint8 crops, 0-255.
        shifts: (N, 3) PCA color shift per image, 0-255 scale.
        mean: (3,) training-set channel mean, 0-255 scale.

    Returns:
        (N, 3, H, W) float32 pixels minus the mean plus the color shift.
    """
    offset = mean.view(1, 3) - shifts
    return pixels.float() - offset.view(-1, 3, 1, 1)


def _crop(image: torch.Tensor, top: int, left: int) -> torch.Tensor:
    return image[:, top : top + CROP, left : left + CROP]


@dataclass(frozen=True, slots=True)
class TrainTransform:
    """Random 224x224 patch, horizontal reflection and PCA color shift (4.1)."""

    augment: AugmentConfig
    pca: ColorPCA

    def __call__(
        self, image: torch.Tensor, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows, cols = image.shape[-2] - CROP, image.shape[-1] - CROP
        if self.augment.random_crop:
            top = int(torch.randint(0, rows + 1, (), generator=generator))
            left = int(torch.randint(0, cols + 1, (), generator=generator))
        else:
            top, left = rows // 2, cols // 2
        crop = _crop(image, top, left)
        if self.augment.flip and torch.rand((), generator=generator) < 0.5:
            crop = crop.flip(-1)
        alphas = torch.randn(3, generator=generator) * self.augment.pca_std
        return crop, pca_shift(self.pca, alphas)


def center_crop(
    image: torch.Tensor, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the central 224x224 patch and no color shift."""
    top, left = (image.shape[-2] - CROP) // 2, (image.shape[-1] - CROP) // 2
    return _crop(image, top, left), torch.zeros(3)


def ten_crop(
    image: torch.Tensor, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the four corner and center patches plus their reflections (4.1)."""
    rows, cols = image.shape[-2] - CROP, image.shape[-1] - CROP
    corners = [(0, 0), (0, cols), (rows, 0), (rows, cols), (rows // 2, cols // 2)]
    patches = [_crop(image, top, left) for top, left in corners]
    return torch.stack(patches + [patch.flip(-1) for patch in patches]), torch.zeros(3)


class JpegDataset(Dataset[tuple[torch.Tensor, torch.Tensor, int]]):
    """Prepared JPEGs of one split; items are requested as (index, seed) pairs."""

    def __init__(
        self,
        split: Split,
        positions: torch.Tensor,
        labels: torch.Tensor,
        transform: Transform,
    ) -> None:
        self.blob = split.blob
        self.offsets = split.offsets[positions]
        self.sizes = split.sizes[positions]
        self.labels = labels
        self.transform = transform
        self._stream: BinaryIO | None = None

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(
        self, item: tuple[int, int]
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        index, seed = item
        image = _decode(self._read(index))
        pixels, shift = self.transform(image, torch.Generator().manual_seed(seed))
        return pixels, shift, int(self.labels[index])

    def __getstate__(self) -> dict[str, object]:
        # An open file cannot be pickled; each DataLoader worker opens its own.
        return {**self.__dict__, "_stream": None}

    def _read(self, index: int) -> bytes:
        if self._stream is None:
            # Opened once per process and kept, rather than once per image.
            self._stream = self.blob.open("rb")
        self._stream.seek(int(self.offsets[index]))
        return self._stream.read(int(self.sizes[index]))


def _decode(data: bytes) -> torch.Tensor:
    with Image.open(io.BytesIO(data)) as image:
        return TF.pil_to_tensor(image.convert("RGB"))


def make_dataset(
    root: Path, name: str, stride: int, transform: Transform
) -> JpegDataset:
    """Build a dataset over every stride-th class of a prepared split."""
    split = load_split(root, name)
    positions, labels = select_classes(split.labels, stride)
    return JpegDataset(split, positions, labels, transform)


class SeededSampler(Sampler[tuple[int, int]]):
    """Yield (index, augmentation seed) pairs that depend only on seed and epoch."""

    def __init__(self, size: int, *, seed: int, shuffle: bool) -> None:
        self.size = size
        self.seed = seed
        self.shuffle = shuffle
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.size

    def __iter__(self) -> Iterator[tuple[int, int]]:
        # Nothing carries over between epochs or depends on the workers, so a run
        # resumed at an epoch boundary sees the same data as an unbroken one.
        generator = torch.Generator().manual_seed(self.seed * 1_000_003 + self.epoch)
        if self.shuffle:
            order = torch.randperm(self.size, generator=generator)
        else:
            order = torch.arange(self.size)
        seeds = torch.randint(0, 2**62, (self.size,), generator=generator)
        return zip(order.tolist(), seeds.tolist(), strict=True)


def seed_worker(worker_id: int) -> None:
    """Seed Python's generator in a DataLoader worker from its torch seed."""
    # Transforms draw from per-sample generators; this covers any other use.
    random.seed(torch.initial_seed() % 2**32)


def build_loader(
    dataset: JpegDataset,
    sampler: SeededSampler,
    config: LoaderConfig,
    *,
    batch_size: int,
    drop_last: bool,
    seed: int,
) -> DataLoader:
    """Wrap a dataset in a DataLoader with seeded, persistent workers."""
    workers = config.workers
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=workers,
        pin_memory=True,
        drop_last=drop_last,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed),
        # Spawning workers is slow on Windows; keep them across epochs.
        persistent_workers=workers > 0,
        prefetch_factor=config.prefetch_factor if workers > 0 else None,
    )


@dataclass(frozen=True, slots=True)
class Loaders:
    """Training and center-crop validation loaders plus the channel mean."""

    train: DataLoader
    train_sampler: SeededSampler
    val: DataLoader
    mean: torch.Tensor


def build_loaders(config: TrainingConfig) -> Loaders:
    """Build the loaders of a training config, checking the class count."""
    root, stride = config.data.root, config.data.class_stride
    mean, pca = load_color_stats(root)
    train = make_dataset(root, "train", stride, TrainTransform(config.augment, pca))
    val = make_dataset(root, "validation", stride, center_crop)
    classes = int(train.labels.max()) + 1
    if classes != config.model.num_classes:
        raise ValueError(
            f"class_stride {stride} keeps {classes} classes, "
            f"the model has {config.model.num_classes}"
        )
    train_sampler = SeededSampler(len(train), seed=config.seed, shuffle=True)
    val_sampler = SeededSampler(len(val), seed=config.seed, shuffle=False)
    batch = config.loader.batch_size
    return Loaders(
        build_loader(
            train,
            train_sampler,
            config.loader,
            batch_size=batch,
            drop_last=True,
            seed=config.seed,
        ),
        train_sampler,
        build_loader(
            val,
            val_sampler,
            config.loader,
            batch_size=batch,
            drop_last=False,
            seed=config.seed,
        ),
        mean,
    )
