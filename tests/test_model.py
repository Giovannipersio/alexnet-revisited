"""Check the AlexNet model against the paper's specification."""

import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from model import AlexNet, FP32LocalResponseNorm

# Exact count for this architecture; the paper rounds it to 60 million.
EXPECTED_PARAMETER_COUNT = 60_965_224
PAPER_WEIGHT_STD = 0.01
BATCH = 2
# Close to ImageNet's per-channel pixel std on the 0-255 scale.
PIXEL_STD = 58.0

# (C, H, W) after each stage. Figure 2 lists the same neuron counts, except
# 253,440 for conv1, which does not match 55 x 55 x 96 = 290,400.
EXPECTED_SHAPES = {
    "conv1": (96, 55, 55),
    "pool1": (96, 27, 27),
    "conv2": (256, 27, 27),
    "pool2": (256, 13, 13),
    "conv3": (384, 13, 13),
    "conv4": (384, 13, 13),
    "conv5": (256, 13, 13),
    "pool5": (256, 6, 6),
    "fc6": (4096,),
    "fc7": (4096,),
    "fc8": (1000,),
}
# Kernel sizes from section 3.5; depths 48 and 192 come from the two-GPU split.
EXPECTED_WEIGHT_SHAPES = {
    "conv1": (96, 3, 11, 11),
    "conv2": (256, 48, 5, 5),
    "conv3": (384, 256, 3, 3),
    "conv4": (384, 192, 3, 3),
    "conv5": (256, 192, 3, 3),
    "fc6": (4096, 256 * 6 * 6),
    "fc7": (4096, 4096),
    "fc8": (1000, 4096),
}
EXPECTED_BIAS = {
    "conv1": 0.0,
    "conv2": 1.0,
    "conv3": 0.0,
    "conv4": 1.0,
    "conv5": 1.0,
    "fc6": 1.0,
    "fc7": 1.0,
    "fc8": 0.0,
}
FEATURE_ORDER = [
    "conv1",
    "relu1",
    "norm1",
    "pool1",
    "conv2",
    "relu2",
    "norm2",
    "pool2",
    "conv3",
    "relu3",
    "conv4",
    "relu4",
    "conv5",
    "relu5",
    "pool5",
]
CLASSIFIER_ORDER = ["flatten", "fc6", "relu6", "drop6", "fc7", "relu7", "drop7", "fc8"]


@pytest.fixture(scope="module")
def model() -> AlexNet:
    """Build one model in eval mode; tests must only read it."""
    # Module scope because building 61M parameters takes about 0.5 s on CPU.
    torch.manual_seed(0)
    return AlexNet().eval()


def _images(batch: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch, 3, 224, 224, generator=generator) * PIXEL_STD


def _layer(model: AlexNet, name: str) -> nn.Conv2d | nn.Linear:
    section = model.classifier if name.startswith("fc") else model.features
    layer = section.get_submodule(name)
    assert isinstance(layer, nn.Conv2d | nn.Linear)
    return layer


def _paper_lrn(a: torch.Tensor) -> torch.Tensor:
    """Apply the section 3.3 formula with the paper's alpha, not divided by n."""
    n, k, alpha, beta = 5, 2.0, 1e-4, 0.75
    channels = a.shape[1]
    out = torch.empty_like(a)
    for i in range(channels):
        lo, hi = max(0, i - n // 2), min(channels - 1, i + n // 2)
        total = a[:, lo : hi + 1].pow(2).sum(dim=1)
        out[:, i] = a[:, i] / (k + alpha * total).pow(beta)
    return out


def test_parameter_count(model: AlexNet) -> None:
    assert sum(p.numel() for p in model.parameters()) == EXPECTED_PARAMETER_COUNT


def test_layer_order_follows_section_3_5(model: AlexNet) -> None:
    assert [name for name, _ in model.features.named_children()] == FEATURE_ORDER
    assert [name for name, _ in model.classifier.named_children()] == CLASSIFIER_ORDER


def test_intermediate_shapes(model: AlexNet) -> None:
    x = _images(BATCH)
    shapes = {}
    layers = [*model.features.named_children(), *model.classifier.named_children()]
    with torch.inference_mode():
        for name, layer in layers:
            x = layer(x)
            shapes[name] = tuple(x.shape[1:])
    assert {name: shapes[name] for name in EXPECTED_SHAPES} == EXPECTED_SHAPES


def test_output_is_float32_logits_per_class(model: AlexNet) -> None:
    with torch.inference_mode():
        out = model(_images(BATCH))
    assert out.shape == (BATCH, 1000)
    assert out.dtype == torch.float32


@pytest.mark.parametrize("size", [223, 227, 239])
def test_rejects_input_sizes_other_than_224(model: AlexNet, size: int) -> None:
    # These sizes reach a 6x6 pool5 and would run silently without the check.
    with pytest.raises(ValueError, match="expected input"):
        model(torch.zeros(1, 3, size, size))


@pytest.mark.parametrize("name", list(EXPECTED_WEIGHT_SHAPES))
def test_weight_shape(model: AlexNet, name: str) -> None:
    assert tuple(_layer(model, name).weight.shape) == EXPECTED_WEIGHT_SHAPES[name]


@pytest.mark.parametrize("name", list(EXPECTED_WEIGHT_SHAPES))
def test_weights_drawn_from_normal_with_std_001(model: AlexNet, name: str) -> None:
    weight = _layer(model, name).weight
    # Both tolerances exceed 5 standard errors for conv1, the smallest layer.
    assert abs(weight.mean().item()) < 6e-4
    assert weight.std().item() == pytest.approx(PAPER_WEIGHT_STD, rel=0.03)


@pytest.mark.parametrize("name", list(EXPECTED_BIAS))
def test_bias_constant(model: AlexNet, name: str) -> None:
    bias = _layer(model, name).bias
    assert torch.equal(bias, torch.full_like(bias, EXPECTED_BIAS[name]))


def test_initial_loss_is_near_uniform_prediction(model: AlexNet) -> None:
    labels = torch.randint(0, 1000, (32,), generator=torch.Generator().manual_seed(1))
    with torch.inference_mode():
        loss = F.cross_entropy(model(_images(32)), labels).item()
    # Sanity bound, not a paper value: it catches exploding initializations.
    assert abs(loss - math.log(1000)) < 1.0


def test_dropout_is_active_only_in_training() -> None:
    torch.manual_seed(0)
    model = AlexNet()
    x = _images(BATCH)
    with torch.inference_mode():
        model.train()
        assert not torch.allclose(model(x), model(x))
        model.eval()
        torch.testing.assert_close(model(x), model(x))


def test_lrn_matches_paper_formula() -> None:
    # Activations near 100 make the alpha term comparable to k, so alpha matters.
    noise = torch.randn(2, 16, 5, 5, generator=torch.Generator().manual_seed(0))
    a = torch.relu(noise * 100.0)
    torch.testing.assert_close(FP32LocalResponseNorm()(a), _paper_lrn(a))


def test_lrn_returns_float32_under_cpu_autocast() -> None:
    x = torch.rand(2, 8, 4, 4).bfloat16()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out = FP32LocalResponseNorm()(x)
    assert out.dtype == torch.float32


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_lrn_survives_float16_overflow_under_cuda_autocast() -> None:
    # 300**2 exceeds the float16 maximum of 65504; a float16 LRN returns 0 here.
    x = torch.full((2, 8, 4, 4), 300.0, device="cuda")
    norm = FP32LocalResponseNorm()
    with torch.amp.autocast("cuda", dtype=torch.float16):
        out = norm(x.half())
    torch.testing.assert_close(out, norm(x))
