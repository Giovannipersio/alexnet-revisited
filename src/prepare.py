"""Turn encoded ImageNet samples into the paper's 256x256 images (section 2)."""

import argparse
import ast
import functools
import io
import logging
import multiprocessing
import re
import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import pyarrow.parquet as pq
import torch
from PIL import Image
from torchvision.transforms.v2 import functional as TF

from records import write_json

STORED_SIZE = 256
# The paper does not name the interpolation; bilinear with antialiasing is the
# torchvision default for PIL images.
INTERPOLATION = TF.InterpolationMode.BILINEAR
SYNSET = re.compile(r"n\d{8}")
CLASSES_VARIABLE = "IMAGENET2012_CLASSES"
# Same quality as cuda-convnet2's make-data (Krizhevsky, 2014).
JPEG_QUALITY = 95
EXPECTED_COUNTS = {"train": 1_281_167, "validation": 50_000}
READ_BATCH_ROWS = 256
logger = logging.getLogger(__name__)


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
    return TF.pil_to_tensor(_resize_and_crop(data))


def _resize_and_crop(data: bytes) -> Image.Image:
    with Image.open(io.BytesIO(data)) as image:
        # ImageNet has some grayscale and CMYK files.
        rgb = image.convert("RGB")
    resized = TF.resize(rgb, [STORED_SIZE], interpolation=INTERPOLATION, antialias=True)
    return TF.center_crop(resized, [STORED_SIZE])


def encode_jpeg(image: Image.Image) -> bytes:
    """Encode a prepared image for storage."""
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return buffer.getvalue()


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


@dataclass(frozen=True, slots=True)
class Moments:
    """Pixel sums from which the channel mean and RGB covariance follow."""

    total: torch.Tensor  # (3,) int64, sum of x over pixels
    outer: torch.Tensor  # (3, 3) int64, sum of x x^T over pixels
    count: int

    def __add__(self, other: Moments) -> Moments:
        return Moments(
            self.total + other.total, self.outer + other.outer, self.count + other.count
        )


def no_moments() -> Moments:
    """Return the moments of zero pixels."""
    return Moments(
        torch.zeros(3, dtype=torch.int64), torch.zeros(3, 3, dtype=torch.int64), 0
    )


def pixel_moments(image: torch.Tensor) -> Moments:
    """Return the pixel moments of a (3, H, W) uint8 image."""
    x = image.reshape(3, -1).double()
    # float64 is exact here: one image sums to at most 65536 * 255**2 < 2**53.
    return Moments(x.sum(dim=1).long(), (x @ x.T).long(), x.shape[1])


def color_statistics(moments: Moments) -> dict[str, object]:
    """Return the channel mean and the PCA of RGB pixel values (section 4.1).

    Eigenvalues are given for 0-255 and 0-1 pixels; eigenvectors are columns,
    sorted by decreasing eigenvalue.
    """
    mean = moments.total.double() / moments.count
    covariance = moments.outer.double() / moments.count - torch.outer(mean, mean)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    order = eigenvalues.argsort(descending=True)
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    return {
        "pixels": moments.count,
        "mean": mean.tolist(),
        "covariance": covariance.tolist(),
        "eigenvalues": eigenvalues.tolist(),
        "eigenvalues_01": (eigenvalues / 255**2).tolist(),
        "eigenvectors": eigenvectors.tolist(),
    }


@dataclass(frozen=True, slots=True)
class PreparedFile:
    """The 256x256 JPEGs of one Parquet file, with labels and pixel moments."""

    jpegs: list[bytes]
    labels: list[int]
    moments: Moments


def prepare_file(parquet_file: Path, synsets: Sequence[str]) -> PreparedFile:
    """Prepare every image of an ImageNet Parquet file, checking each label."""
    jpegs: list[bytes] = []
    labels: list[int] = []
    moments = no_moments()
    with pq.ParquetFile(parquet_file) as reader:
        columns = ["image", "label"]
        for batch in reader.iter_batches(batch_size=READ_BATCH_ROWS, columns=columns):
            for row in batch.to_pylist():
                check_label(row["image"]["path"], row["label"], synsets)
                image = _resize_and_crop(row["image"]["bytes"])
                jpegs.append(encode_jpeg(image))
                labels.append(row["label"])
                moments += pixel_moments(TF.pil_to_tensor(image))
    return PreparedFile(jpegs, labels, moments)


def write_split(
    dest: Path, name: str, files: Iterable[PreparedFile]
) -> tuple[int, Moments]:
    """Concatenate JPEGs into <name>.bin and save offsets, sizes and labels.

    Returns:
        The number of images written and their summed pixel moments.
    """
    offsets: list[int] = []
    sizes: list[int] = []
    labels: list[int] = []
    moments = no_moments()
    blob = dest / f"{name}.bin"
    tmp = blob.with_name(blob.name + ".tmp")
    with tmp.open("wb") as stream:
        for prepared in files:
            for data, label in zip(prepared.jpegs, prepared.labels, strict=True):
                offsets.append(stream.tell())
                sizes.append(len(data))
                labels.append(label)
                stream.write(data)
            moments += prepared.moments
    tmp.replace(blob)
    index = {"offsets": offsets, "sizes": sizes, "labels": labels}
    index_file = dest / f"{name}_index.pt"
    index_tmp = index_file.with_name(index_file.name + ".tmp")
    torch.save(
        {key: torch.tensor(value, dtype=torch.int64) for key, value in index.items()},
        index_tmp,
    )
    index_tmp.replace(index_file)
    return len(labels), moments


def _prepare_split(
    files: list[Path], dest: Path, split: str, synsets: list[str], workers: int
) -> tuple[int, Moments]:
    work = functools.partial(prepare_file, synsets=synsets)
    context = multiprocessing.get_context("spawn")
    with context.Pool(workers, initializer=_init_worker) as pool:
        results = _logged(pool.imap(work, files), split, len(files))
        count, moments = write_split(dest, split, results)
    if count != EXPECTED_COUNTS[split]:
        raise ValueError(
            f"{split}: wrote {count} images, expected {EXPECTED_COUNTS[split]}"
        )
    return count, moments


def _init_worker() -> None:
    # One thread per worker process keeps the CPU from being oversubscribed.
    torch.set_num_threads(1)


def _logged(
    results: Iterator[PreparedFile], split: str, total: int
) -> Iterator[PreparedFile]:
    start = time.perf_counter()
    for done, result in enumerate(results, start=1):
        yield result
        if done % 10 == 0 or done == total:
            elapsed = time.perf_counter() - start
            left = elapsed / done * (total - done)
            logger.info(
                "%s: %d/%d files, %.0f s elapsed, ~%.0f s left",
                split,
                done,
                total,
                elapsed,
                left,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Store ImageNet as 256x256 JPEGs.")
    parser.add_argument(
        "--source", type=Path, required=True, help="Parquet dataset root"
    )
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    synsets = list(read_class_names(args.source / "classes.py"))
    args.dest.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    moments: dict[str, Moments] = {}
    for split in ("validation", "train"):
        files = sorted((args.source / "data").glob(f"{split}-*.parquet"))
        counts[split], moments[split] = _prepare_split(
            files, args.dest, split, synsets, args.workers
        )
    stats = {
        "counts": counts,
        "size": STORED_SIZE,
        "jpeg_quality": JPEG_QUALITY,
        "interpolation": "bilinear with antialiasing (Pillow)",
        "train": color_statistics(moments["train"]),
    }
    write_json(args.dest / "stats.json", stats)
    logger.info("done: %s", counts)


if __name__ == "__main__":
    main()
