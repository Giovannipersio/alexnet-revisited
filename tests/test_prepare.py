"""Check the ImageNet preparation against section 2 of the paper."""

import io
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image
from torchvision.transforms.v2 import functional as TF

from prepare import (
    STORED_SIZE,
    channel_mean,
    check_label,
    color_statistics,
    pixel_moments,
    prepare_file,
    prepare_image,
    read_class_names,
    read_samples,
    synset_of,
    write_split,
)

SYNSETS = ["n01440764", "n01443537", "n01484850"]
# Same layout as the dataset's classes.py. The raise proves it is never run.
CLASSES_SOURCE = """from collections import OrderedDict

raise SystemExit("classes.py must be parsed, not executed")

IMAGENET2012_CLASSES = OrderedDict(
    {
        "n01440764": "tench, Tinca tinca",
        "n01443537": "goldfish, Carassius auratus",
        "n01484850": "great white shark, white shark",
    }
)
"""


def _encode(image: Image.Image, image_format: str = "PNG") -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


def _noise(width: int, height: int, seed: int = 0) -> Image.Image:
    pixels = random.Random(seed).randbytes(width * height * 3)
    return Image.frombytes("RGB", (width, height), pixels)


def _file_name(synset: str, index: int) -> str:
    return f"{synset}_{index}_{synset}.JPEG"


def _write_parquet(path: Path, rows: list[tuple[bytes, str, int]]) -> None:
    table = pa.table(
        {
            "image": [{"bytes": data, "path": name} for data, name, _ in rows],
            "label": [label for _, _, label in rows],
        }
    )
    # Small row groups so that reading crosses group boundaries.
    pq.write_table(table, path, row_group_size=2)


@pytest.mark.parametrize(
    "size", [(400, 300), (300, 400), (256, 256), (100, 80), (1000, 257)]
)
def test_prepare_image_returns_256_square_uint8(size: tuple[int, int]) -> None:
    image = prepare_image(_encode(_noise(*size), "JPEG"))
    assert image.shape == (3, STORED_SIZE, STORED_SIZE)
    assert image.dtype == torch.uint8


def test_prepare_image_is_bilinear_resize_then_center_crop() -> None:
    image = _noise(600, 300)
    # Shorter side 300 -> 256 makes the longer 512; the central crop starts at 128.
    resized = image.resize((512, 256), Image.Resampling.BILINEAR)
    expected = TF.pil_to_tensor(resized.crop((128, 0, 384, 256)))
    torch.testing.assert_close(prepare_image(_encode(image)), expected)


@pytest.mark.parametrize(("width", "height"), [(768, 256), (256, 768)])
def test_prepare_image_keeps_the_central_band(width: int, height: int) -> None:
    image = Image.new("RGB", (width, height), (255, 0, 0))
    middle = (256, 0, 512, 256) if width > height else (0, 256, 256, 512)
    image.paste((0, 255, 0), middle)
    green = torch.tensor([0, 255, 0], dtype=torch.uint8).view(3, 1, 1)
    expected = green.expand(3, STORED_SIZE, STORED_SIZE)
    torch.testing.assert_close(prepare_image(_encode(image)), expected)


def test_prepare_image_converts_grayscale_to_rgb() -> None:
    image = prepare_image(_encode(Image.new("L", (300, 300), 77)))
    torch.testing.assert_close(image, torch.full_like(image, 77))


def test_prepare_image_converts_cmyk_to_rgb() -> None:
    magenta_ink = Image.new("CMYK", (256, 256), (0, 255, 0, 0))
    mean = prepare_image(_encode(magenta_ink, "JPEG")).float().mean(dim=(1, 2))
    # JPEG is lossy, so check the color rather than exact values.
    assert mean[0] > 200
    assert mean[1] < 50
    assert mean[2] > 200


@pytest.mark.parametrize(
    ("path", "synset"),
    [
        ("n03954731_53652_n03954731.JPEG", "n03954731"),
        ("ILSVRC2012_val_00000001_n01751748.JPEG", "n01751748"),
        ("train/n01440764_10026_n01440764.JPEG", "n01440764"),
    ],
)
def test_synset_of_reads_the_end_of_the_name(path: str, synset: str) -> None:
    assert synset_of(path) == synset


@pytest.mark.parametrize("path", ["n0144076_1.JPEG", "image.jpg", ""])
def test_synset_of_rejects_names_without_synset(path: str) -> None:
    with pytest.raises(ValueError, match="no synset"):
        synset_of(path)


def test_check_label_accepts_the_matching_synset() -> None:
    check_label(_file_name(SYNSETS[1], 7), 1, SYNSETS)


@pytest.mark.parametrize("label", [0, 2])
def test_check_label_rejects_another_synset(label: int) -> None:
    with pytest.raises(ValueError, match=SYNSETS[1]):
        check_label(_file_name(SYNSETS[1], 7), label, SYNSETS)


@pytest.mark.parametrize("label", [-1, 3])
def test_check_label_rejects_labels_out_of_range(label: int) -> None:
    with pytest.raises(ValueError, match="outside"):
        check_label(_file_name(SYNSETS[0], 7), label, SYNSETS)


def test_read_class_names_parses_without_running(tmp_path: Path) -> None:
    path = tmp_path / "classes.py"
    path.write_text(CLASSES_SOURCE, encoding="utf-8")
    names = read_class_names(path)
    assert list(names) == SYNSETS
    assert names["n01443537"] == "goldfish, Carassius auratus"


def test_read_class_names_rejects_unsorted_synsets(tmp_path: Path) -> None:
    path = tmp_path / "classes.py"
    swapped = CLASSES_SOURCE.replace("n01440764", "n09999999")
    path.write_text(swapped, encoding="utf-8")
    with pytest.raises(ValueError, match="not sorted"):
        read_class_names(path)


def test_read_class_names_requires_the_mapping(tmp_path: Path) -> None:
    path = tmp_path / "classes.py"
    path.write_text("OTHER = {'n01440764': 'tench'}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="IMAGENET2012_CLASSES"):
        read_class_names(path)


def test_read_samples_returns_the_first_rows(tmp_path: Path) -> None:
    rows = [
        (_encode(_noise(300, 260, seed=i)), _file_name(SYNSETS[i % 3], i), i % 3)
        for i in range(5)
    ]
    _write_parquet(tmp_path / "train.parquet", rows)
    images, labels = read_samples(tmp_path / "train.parquet", 3, SYNSETS)
    assert images.shape == (3, 3, STORED_SIZE, STORED_SIZE)
    assert images.dtype == torch.uint8
    assert labels.tolist() == [0, 1, 2]
    assert labels.dtype == torch.int64
    torch.testing.assert_close(images[2], prepare_image(rows[2][0]))


def test_read_samples_rejects_a_wrong_label(tmp_path: Path) -> None:
    data = _encode(_noise(300, 260))
    rows = [(data, _file_name(SYNSETS[0], 0), 0), (data, _file_name(SYNSETS[0], 1), 1)]
    _write_parquet(tmp_path / "train.parquet", rows)
    with pytest.raises(ValueError, match="label 1"):
        read_samples(tmp_path / "train.parquet", 2, SYNSETS)


def test_read_samples_needs_enough_rows(tmp_path: Path) -> None:
    data = _encode(_noise(300, 260))
    rows = [(data, _file_name(SYNSETS[0], i), 0) for i in range(2)]
    _write_parquet(tmp_path / "train.parquet", rows)
    with pytest.raises(ValueError, match="has 2 rows"):
        read_samples(tmp_path / "train.parquet", 3, SYNSETS)


def test_channel_mean_is_exact() -> None:
    images = torch.zeros(2, 3, 4, 4, dtype=torch.uint8)
    images[:, 0] = 255
    images[0, 1] = 100
    images[1, 1] = 101
    images[:, 2, :2] = 1
    expected = torch.tensor([255.0, 100.5, 0.5], dtype=torch.float64)
    torch.testing.assert_close(channel_mean(images), expected)


def test_pixel_moments_are_exact_sums() -> None:
    image = torch.randint(0, 256, (3, 8, 8), generator=torch.Generator().manual_seed(0))
    image = image.to(torch.uint8)
    moments = pixel_moments(image)
    x = image.reshape(3, -1).long()
    assert moments.count == 64
    assert torch.equal(moments.total, x.sum(dim=1))
    expected = torch.tensor(
        [[int((x[c] * x[d]).sum()) for d in range(3)] for c in range(3)]
    )
    assert torch.equal(moments.outer, expected)


def test_color_statistics_give_the_mean_and_principal_components() -> None:
    images = torch.randint(
        0, 256, (4, 3, 16, 16), generator=torch.Generator().manual_seed(1)
    )
    images = images.to(torch.uint8)
    moments = pixel_moments(images[0])
    for image in images[1:]:
        moments += pixel_moments(image)
    stats = color_statistics(moments)
    pixels = images.permute(1, 0, 2, 3).reshape(3, -1).double()
    covariance = torch.cov(pixels, correction=0)
    torch.testing.assert_close(
        torch.tensor(stats["mean"], dtype=torch.float64), pixels.mean(dim=1)
    )
    torch.testing.assert_close(
        torch.tensor(stats["covariance"], dtype=torch.float64), covariance
    )
    values = torch.tensor(stats["eigenvalues"], dtype=torch.float64)
    vectors = torch.tensor(stats["eigenvectors"], dtype=torch.float64)
    assert values.tolist() == sorted(values.tolist(), reverse=True)
    torch.testing.assert_close(covariance @ vectors, vectors * values)
    torch.testing.assert_close(
        torch.tensor(stats["eigenvalues_01"], dtype=torch.float64), values / 255**2
    )


def test_prepare_file_and_write_split_round_trip(tmp_path: Path) -> None:
    gradient = Image.linear_gradient("L").resize((300, 260)).convert("RGB")
    rows = [(_encode(gradient), _file_name(SYNSETS[i], i), i) for i in range(3)]
    _write_parquet(tmp_path / "train.parquet", rows)
    prepared = prepare_file(tmp_path / "train.parquet", SYNSETS)
    assert prepared.labels == [0, 1, 2]
    assert prepared.moments.count == 3 * STORED_SIZE**2
    count, moments = write_split(tmp_path, "train", [prepared, prepared])
    assert count == 6
    assert moments.count == 2 * prepared.moments.count
    index = torch.load(tmp_path / "train_index.pt", weights_only=True)
    assert index["labels"].tolist() == [0, 1, 2, 0, 1, 2]
    blob = (tmp_path / "train.bin").read_bytes()
    start, size = int(index["offsets"][4]), int(index["sizes"][4])
    decoded = prepare_image(blob[start : start + size])
    expected = prepare_image(rows[1][0])
    assert (decoded.float() - expected.float()).abs().mean() < 2
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "train.bin",
        "train.parquet",
        "train_index.pt",
    ]


def test_prepare_file_rejects_a_wrong_label(tmp_path: Path) -> None:
    rows = [(_encode(_noise(300, 260)), _file_name(SYNSETS[0], 0), 2)]
    _write_parquet(tmp_path / "train.parquet", rows)
    with pytest.raises(ValueError, match="label 2"):
        prepare_file(tmp_path / "train.parquet", SYNSETS)
