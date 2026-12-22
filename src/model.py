"""AlexNet as specified by Krizhevsky, Sutskever and Hinton (2012)."""

from collections import OrderedDict

import torch
from torch import nn

INPUT_SHAPE = (3, 224, 224)
INIT_STD = 0.01
# Biases of 1 give the ReLUs positive inputs early in training (section 5).
BIAS_ONE_LAYERS = frozenset({"conv2", "conv4", "conv5", "fc6", "fc7"})


class FP32LocalResponseNorm(nn.Module):
    """Local response normalization that always runs in float32."""

    def __init__(self) -> None:
        super().__init__()
        # PyTorch divides alpha by size: 5e-4 / 5 is the paper's 1e-4.
        self.norm = nn.LocalResponseNorm(size=5, alpha=5e-4, beta=0.75, k=2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # In float16 the squared activations can overflow.
        with torch.amp.autocast(x.device.type, enabled=False):
            return self.norm(x.float())


class AlexNet(nn.Module):
    """Single-GPU AlexNet; groups=2 reproduces the two-GPU connectivity."""

    def __init__(self, *, num_classes: int = 1000, dropout: float = 0.5) -> None:
        super().__init__()
        self.features = nn.Sequential(
            OrderedDict(
                [
                    # padding=2 so that a 224x224 input yields 55x55 maps.
                    ("conv1", nn.Conv2d(3, 96, kernel_size=11, stride=4, padding=2)),
                    ("relu1", nn.ReLU(inplace=True)),
                    ("norm1", FP32LocalResponseNorm()),
                    ("pool1", nn.MaxPool2d(kernel_size=3, stride=2)),
                    ("conv2", nn.Conv2d(96, 256, kernel_size=5, padding=2, groups=2)),
                    ("relu2", nn.ReLU(inplace=True)),
                    ("norm2", FP32LocalResponseNorm()),
                    ("pool2", nn.MaxPool2d(kernel_size=3, stride=2)),
                    ("conv3", nn.Conv2d(256, 384, kernel_size=3, padding=1)),
                    ("relu3", nn.ReLU(inplace=True)),
                    ("conv4", nn.Conv2d(384, 384, kernel_size=3, padding=1, groups=2)),
                    ("relu4", nn.ReLU(inplace=True)),
                    ("conv5", nn.Conv2d(384, 256, kernel_size=3, padding=1, groups=2)),
                    ("relu5", nn.ReLU(inplace=True)),
                    ("pool5", nn.MaxPool2d(kernel_size=3, stride=2)),
                ]
            )
        )
        # Dropout acts on the outputs of fc6 and fc7 (section 4.2), unlike
        # torchvision, which drops the inputs of fc6 and fc7.
        self.classifier = nn.Sequential(
            OrderedDict(
                [
                    ("flatten", nn.Flatten()),
                    ("fc6", nn.Linear(256 * 6 * 6, 4096)),
                    ("relu6", nn.ReLU(inplace=True)),
                    ("drop6", nn.Dropout(p=dropout)),
                    ("fc7", nn.Linear(4096, 4096)),
                    ("relu7", nn.ReLU(inplace=True)),
                    ("drop7", nn.Dropout(p=dropout)),
                    ("fc8", nn.Linear(4096, num_classes)),
                ]
            )
        )
        self._init_parameters()

    def _init_parameters(self) -> None:
        """Draw weights from N(0, 0.01) and set biases to 1 or 0 (section 5)."""
        layers = [*self.features.named_children(), *self.classifier.named_children()]
        for name, layer in layers:
            if isinstance(layer, nn.Conv2d | nn.Linear):
                nn.init.normal_(layer.weight, mean=0.0, std=INIT_STD)
                bias = 1.0 if name in BIAS_ONE_LAYERS else 0.0
                nn.init.constant_(layer.bias, bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map images to class logits.

        Args:
            x: (N, 3, 224, 224) images, 0-255 pixels minus the channel mean.

        Returns:
            (N, num_classes) raw logits, before softmax.
        """
        if x.shape[1:] != INPUT_SHAPE:
            # Sizes 223 to 239 also reach a 6x6 pool5 and would run silently.
            raise ValueError(
                f"expected input (N, *{INPUT_SHAPE}), got {tuple(x.shape)}"
            )
        return self.classifier(self.features(x))
