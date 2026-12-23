"""Turn encoded ImageNet samples into the paper's 256x256 images (section 2)."""

import ast
import io
import re
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import pyarrow.parquet as pq
import torch
from PIL import Image
from torchvision.transforms.v2 import functional as TF

STORED_SIZE = 256
# The paper does not name the interpolation; bilinear with antialiasing is the
# torchvision default for PIL images.
INTERPOLATION = TF.InterpolationMode.BILINEAR
SYNSET = re.compile(r"n\d{8}")
CLASSES_VARIABLE = "IMAGENET2012_CLASSES"


def read_class_names(classes_file: Path) -> dict[str, str]:
    """Map synset IDs to class names, in label order."""
    # The file is downloaded code: parse it, never import or run it.
    tree = ast.parse(classes_file.read_text(encoding="utf-8"))
    names = ast.literal_eval(_class_dict(tree, classes_file))
    synsets = list(names)
    invalid = [synset for synset in synsets if not SYNSET.fullmatch(synset)]
    if invalid:
        raise ValueError(f"{classes_file.name}: invalid synset IDs {invalid[:5]}")
    # Labels index the sorted synset list; any other order would shift them.
    if synsets != sorted(synsets):
        raise ValueError(f"{classes_file.name}: synset IDs are not sorted")
    return names


def _class_dict(tree: ast.Module, source: Path) -> ast.Dict:
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if any(
            isinstance(t, ast.Name) and t.id == CLASSES_VARIABLE for t in node.targets
        ):
            for inner in ast.walk(node.value):
                if isinstance(inner, ast.Dict):
                    return inner
    raise ValueError(f"{source.name}: no dict assigned to {CLASSES_VARIABLE}")


def synset_of(path: str) -> str:
    """Return the synset ID that ends an ImageNet file name."""
    # Train files in the Parquet shards are named like n03954731_53652_n03954731.JPEG.
    synset = PurePosixPath(path).stem.rsplit("_", 1)[-1]
    if not SYNSET.fullmatch(synset):
        raise ValueError(f"no synset ID at the end of {path!r}")
    return synset


def check_label(path: str, label: int, synsets: Sequence[str]) -> None:
    """Raise ValueError unless the label names the synset in the file name."""
    # Label -1 (the test split) would silently index the last synset.
    if not 0 <= label < len(synsets):
        raise ValueError(f"label {label} outside 0..{len(synsets) - 1} for {path!r}")
    expected = synset_of(path)
    if synsets[label] != expected:
        raise ValueError(
            f"label {label} is {synsets[label]}, but {path!r} is {expected}"
        )


def prepare_image(data: bytes) -> torch.Tensor:
    """Rescale the shorter side to 256 and crop the central 256x256 patch.

    Args:
        data: An encoded image file (JPEG, PNG, ...).

    Returns:
        (3, 256, 256) uint8 RGB tensor, pixels 0-255.
    """
    with Image.open(io.BytesIO(data)) as image:
        # ImageNet has some grayscale and CMYK files.
        rgb = image.convert("RGB")
    resized = TF.resize(rgb, [STORED_SIZE], interpolation=INTERPOLATION, antialias=True)
    return TF.pil_to_tensor(TF.center_crop(resized, [STORED_SIZE]))


def read_samples(
    parquet_file: Path, count: int, synsets: Sequence[str]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare the first rows of an ImageNet Parquet file, checking every label.

    Returns:
        (count, 3, 256, 256) uint8 images and (count,) int64 labels.
    """
    rows = _first_rows(parquet_file, count)
    for row in rows:
        check_label(row["image"]["path"], row["label"], synsets)
    images = torch.stack([prepare_image(row["image"]["bytes"]) for row in rows])
    labels = torch.tensor([row["label"] for row in rows], dtype=torch.int64)
    return images, labels


def _first_rows(parquet_file: Path, count: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with pq.ParquetFile(parquet_file) as reader:
        for batch in reader.iter_batches(batch_size=count, columns=["image", "label"]):
            rows.extend(batch.to_pylist())
            if len(rows) >= count:
                return rows[:count]
    raise ValueError(f"{parquet_file.name} has {len(rows)} rows, expected {count}")


def channel_mean(images: torch.Tensor) -> torch.Tensor:
    """Return the per-channel mean of (N, 3, H, W) uint8 images as float64, 0-255."""
    # Integer sums are exact; a float32 sum over millions of pixels is not.
    total = images.sum(dim=(0, 2, 3), dtype=torch.int64)
    return total.double() / (images.numel() // images.shape[1])
