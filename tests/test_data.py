"""Check reading, sampling and the augmentation of section 4.1."""

import pickle
from pathlib import Path

import pytest
import torch
from torchvision.transforms.v2 import functional as TF

from config import AugmentConfig, LoaderConfig
from data import (
    CROP,
    ColorPCA,
    JpegDataset,
    SeededSampler,
    TrainTransform,
    build_loader,
    center_crop,
    load_split,
    pca_shift,
    select_classes,
    ten_crop,
    to_input,
)
from prepare import PreparedFile, encode_jpeg, no_moments, write_split

SIDE = 256
SPAN = SIDE - CROP
IDENTITY_PCA = ColorPCA(torch.tensor([0.2, 0.02, 0.002]), torch.eye(3))
PAPER_AUGMENT = AugmentConfig(random_crop=True, flip=True, pca_std=0.1)


def _position_image() -> torch.Tensor:
    # Channel 0 holds the row and channel 1 the column, so a crop shows its offset.
    rows = torch.arange(SIDE).view(SIDE, 1).expand(SIDE, SIDE)
    cols = torch.arange(SIDE).view(1, SIDE).expand(SIDE, SIDE)
    return torch.stack([rows, cols, torch.zeros_like(rows)]).to(torch.uint8)


def _offset(crop: torch.Tensor) -> tuple[int, int, bool]:
    flipped = bool(crop[1, 0, 0] > crop[1, 0, -1])
    left = int(crop[1, 0, -1] if flipped else crop[1, 0, 0])
    return int(crop[0, 0, 0]), left, flipped


def _generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def test_select_classes_keeps_every_stride_and_renumbers() -> None:
    labels = torch.tensor([0, 5, 10, 20, 990, 999, 10])
    positions, renumbered = select_classes(labels, 10)
    assert positions.tolist() == [0, 2, 3, 4, 6]
    assert renumbered.tolist() == [0, 1, 2, 99, 1]


def test_sampler_depends_only_on_seed_and_epoch() -> None:
    sampler = SeededSampler(50, seed=3, shuffle=True)
    sampler.set_epoch(2)
    first = list(sampler)
    assert list(sampler) == first
    assert sorted(index for index, _ in first) == list(range(50))
    resumed = SeededSampler(50, seed=3, shuffle=True)
    resumed.set_epoch(2)
    assert list(resumed) == first
    sampler.set_epoch(3)
    assert list(sampler) != first


def test_sampler_without_shuffle_keeps_the_order() -> None:
    sampler = SeededSampler(5, seed=0, shuffle=False)
    assert [index for index, _ in sampler] == [0, 1, 2, 3, 4]


def test_train_transform_takes_every_224_window_and_flips() -> None:
    image = _position_image()
    transform = TrainTransform(PAPER_AUGMENT, IDENTITY_PCA)
    seen = set()
    for seed in range(600):
        crop, _ = transform(image, _generator(seed))
        assert crop.shape == (3, CROP, CROP)
        top, left, flipped = _offset(crop)
        expected = image[:, top : top + CROP, left : left + CROP]
        torch.testing.assert_close(crop, expected.flip(-1) if flipped else expected)
        seen.add((top, left, flipped))
    assert {top for top, _, _ in seen} == set(range(SPAN + 1))
    assert {left for _, left, _ in seen} == set(range(SPAN + 1))
    assert {flipped for _, _, flipped in seen} == {False, True}


def test_train_transform_without_augmentation_is_the_center_crop() -> None:
    plain = AugmentConfig(random_crop=False, flip=False, pca_std=0.0)
    crop, shift = TrainTransform(plain, IDENTITY_PCA)(_position_image(), _generator(0))
    assert _offset(crop) == (SPAN // 2, SPAN // 2, False)
    torch.testing.assert_close(shift, torch.zeros(3))


def test_pca_shift_uses_eigenvalues_of_0_1_pixels() -> None:
    shift = pca_shift(IDENTITY_PCA, torch.tensor([0.1, 0.0, 0.0]))
    torch.testing.assert_close(shift, torch.tensor([255 * 0.1 * 0.2, 0.0, 0.0]))


def test_pca_alphas_have_the_configured_std() -> None:
    unit = ColorPCA(torch.ones(3), torch.eye(3))
    transform = TrainTransform(PAPER_AUGMENT, unit)
    shifts = torch.stack(
        [transform(_position_image(), _generator(s))[1] for s in range(3000)]
    )
    assert (shifts / 255).std(dim=0).tolist() == pytest.approx([0.1] * 3, rel=0.1)


def test_center_crop_starts_at_16() -> None:
    crop, shift = center_crop(_position_image(), _generator(0))
    assert _offset(crop) == (16, 16, False)
    torch.testing.assert_close(shift, torch.zeros(3))


def test_ten_crop_takes_corners_center_and_reflections() -> None:
    crops, _ = ten_crop(_position_image(), _generator(0))
    assert crops.shape == (10, 3, CROP, CROP)
    offsets = [_offset(crop) for crop in crops]
    corners = [(0, 0), (0, SPAN), (SPAN, 0), (SPAN, SPAN), (16, 16)]
    assert offsets == [(*c, False) for c in corners] + [(*c, True) for c in corners]


def test_to_input_subtracts_the_mean_and_adds_the_shift() -> None:
    pixels = torch.full((2, 3, 4, 4), 100, dtype=torch.uint8)
    shifts = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    inputs = to_input(pixels, shifts, torch.tensor([100.0, 50.0, 0.0]))
    torch.testing.assert_close(inputs[0, :, 0, 0], torch.tensor([1.0, 52.0, 103.0]))
    torch.testing.assert_close(inputs[1, :, 0, 0], torch.tensor([0.0, 50.0, 100.0]))


def _smooth_image(shade: int) -> torch.Tensor:
    gradient = torch.arange(SIDE).view(1, SIDE).expand(SIDE, SIDE) // 2
    return torch.stack([gradient, gradient.T, torch.full_like(gradient, shade)]).to(
        torch.uint8
    )


def _prepared_dataset(tmp_path: Path) -> tuple[JpegDataset, list[torch.Tensor]]:
    images = [_smooth_image(shade) for shade in (30, 90, 150)]
    jpegs = [encode_jpeg(TF.to_pil_image(image)) for image in images]
    write_split(tmp_path, "train", [PreparedFile(jpegs, [0, 10, 25], no_moments())])
    split = load_split(tmp_path, "train")
    positions, labels = select_classes(split.labels, 10)
    return JpegDataset(split, positions, labels, center_crop), images


def test_dataset_reads_prepared_jpegs(tmp_path: Path) -> None:
    dataset, images = _prepared_dataset(tmp_path)
    assert len(dataset) == 2
    pixels, shift, label = dataset[(1, 0)]
    assert label == 1
    expected = images[1][:, 16:240, 16:240]
    # JPEG at quality 95 is close to, not equal to, the original.
    assert (pixels.float() - expected.float()).abs().mean() < 2
    torch.testing.assert_close(shift, torch.zeros(3))
    restored = pickle.loads(pickle.dumps(dataset))
    torch.testing.assert_close(restored[(1, 0)][0], pixels)


def test_loader_batches_crops_shifts_and_labels(tmp_path: Path) -> None:
    dataset, _ = _prepared_dataset(tmp_path)
    config = LoaderConfig(batch_size=2, workers=0, prefetch_factor=2)
    sampler = SeededSampler(len(dataset), seed=0, shuffle=True)
    loader = build_loader(
        dataset, sampler, config, batch_size=2, drop_last=False, seed=0
    )
    pixels, shifts, labels = next(iter(loader))
    assert pixels.shape == (2, 3, CROP, CROP)
    assert pixels.dtype == torch.uint8
    assert shifts.shape == (2, 3)
    assert sorted(labels.tolist()) == [0, 1]
