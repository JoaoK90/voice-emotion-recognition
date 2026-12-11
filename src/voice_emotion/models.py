"""CNN architectures and the one function that builds any of them from the config.

``EmotionNet`` wraps every backbone: waveform in, log-mel image, SpecAugment
while training, then the CNN, then class scores.
"""

import itertools
from collections.abc import Callable
from typing import Self

from torch import Tensor, nn
from torchvision.models import ResNet18_Weights, resnet18

from voice_emotion.config import (
    Config,
    DilatedCnnConfig,
    ModelConfig,
    ResNetConfig,
    ScratchCnnConfig,
)
from voice_emotion.features import LogMel, SpecAugment


class EmotionNet(nn.Module):
    """``LogMel`` front-end, SpecAugment, then a CNN backbone.

    Every architecture shares this wrapper, so they all take the same input (a
    batch of waveforms ``[batch, samples]``) and give the same output (one
    unnormalised score per class, ``[batch, classes]``). SpecAugment only acts
    in training mode. The demo shows ``front_end(waveforms)``, the very image
    the backbone classifies.
    """

    def __init__(self, front_end: LogMel, augment: SpecAugment, backbone: nn.Module) -> None:
        super().__init__()
        self.front_end = front_end
        self.augment = augment
        self.backbone = backbone

    def forward(self, waveforms: Tensor) -> Tensor:
        """Score every class for every waveform of the batch."""
        images = self.augment(self.front_end(waveforms))
        # Backbones see a one-channel image: [batch, 1, mels, frames].
        scores: Tensor = self.backbone(images[:, None])
        return scores


# Model 1: a CNN trained from scratch (slide 17).


def _block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Two 3x3 convolutions with batch-norm and ReLU, then a 2x2 max-pooling."""
    layers: list[nn.Module] = []
    for channels_in in (in_channels, out_channels):
        layers += [
            nn.Conv2d(channels_in, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
    return nn.Sequential(*layers, nn.MaxPool2d(2))


class ScratchCnn(nn.Module):
    """Convolution blocks, global average pooling, dropout and one linear layer.

    With the four blocks of the default config (32 to 256 channels) it has
    about 1.2 million parameters. Global average pooling makes the output
    independent of the image width, so any clip duration works.
    """

    def __init__(self, config: ScratchCnnConfig, n_classes: int) -> None:
        super().__init__()
        widths = (1, *config.channels)
        self.features = nn.Sequential(
            *(_block(c_in, c_out) for c_in, c_out in itertools.pairwise(widths))
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(config.dropout),
            nn.Linear(config.channels[-1], n_classes),
        )

    def forward(self, images: Tensor) -> Tensor:
        """Map images ``[batch, 1, mels, frames]`` to scores ``[batch, classes]``."""
        scores: Tensor = self.head(self.features(images))
        return scores


# Model 2: transfer learning from ResNet-18 trained on ImageNet (slide 18).

_RGB_CHANNELS = 3


class ResNetTransfer(nn.Module):
    """ResNet-18 whose 1,000 ImageNet classes are replaced by a new linear head.

    The log-mel image is copied into three channels so it looks like an RGB
    picture to the pretrained first layer. With ``freeze_backbone`` only the
    head learns. The frozen part then also stays in evaluation mode, so its
    batch-norm layers keep the ImageNet statistics instead of drifting
    towards ours.
    """

    def __init__(self, config: ResNetConfig, n_classes: int) -> None:
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if config.pretrained else None
        self.backbone = resnet18(weights=weights)
        self.frozen = config.freeze_backbone
        if self.frozen:
            self.backbone.requires_grad_(False)
        # A new layer is trainable whatever happened to the backbone above.
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, n_classes)

    def train(self, mode: bool = True) -> Self:
        """Switch to training mode, keeping a frozen backbone in evaluation mode."""
        super().train(mode)
        if self.frozen:
            self.backbone.eval()
            self.backbone.fc.train(mode)
        return self

    def forward(self, images: Tensor) -> Tensor:
        """Map images ``[batch, 1, mels, frames]`` to scores ``[batch, classes]``."""
        scores: Tensor = self.backbone(images.expand(-1, _RGB_CHANNELS, -1, -1))
        return scores


# Model 3: a CNN with dilated convolutions along time (slide 19).

# Halve the mel axis after every second block; time is never pooled.
_POOL_EVERY = 2
_FREQUENCY_POOL = (2, 1)


def _conv(channels_in: int, channels_out: int, dilation: int = 1) -> nn.Sequential:
    """3x3 convolution, batch-norm and ReLU, dilated along time only.

    The padding equals the dilation, so the image keeps its size.
    """
    return nn.Sequential(
        nn.Conv2d(
            channels_in,
            channels_out,
            kernel_size=3,
            padding=(1, dilation),
            dilation=(1, dilation),
            bias=False,
        ),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(inplace=True),
    )


class _ResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.conv = _conv(channels, channels, dilation)

    def forward(self, images: Tensor) -> Tensor:
        residual: Tensor = self.conv(images)
        return images + residual


class DilatedCnn(nn.Module):
    """A stem convolution, one residual block per dilation rate, then the usual head.

    A 3x3 kernel with dilation ``d`` spans ``2d + 1`` frames, so rates 1 to 32
    let one output see about 130 frames (1.3 s) while every frame keeps its
    10 ms resolution. Only the mel axis is pooled.
    """

    def __init__(self, config: DilatedCnnConfig, n_classes: int) -> None:
        super().__init__()
        layers: list[nn.Module] = [_conv(1, config.channels), nn.MaxPool2d(_FREQUENCY_POOL)]
        for position, dilation in enumerate(config.dilations, start=1):
            layers.append(_ResidualBlock(config.channels, dilation))
            if position % _POOL_EVERY == 0:
                layers.append(nn.MaxPool2d(_FREQUENCY_POOL))
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(config.dropout),
            nn.Linear(config.channels, n_classes),
        )

    def forward(self, images: Tensor) -> Tensor:
        """Map images ``[batch, 1, mels, frames]`` to scores ``[batch, classes]``."""
        scores: Tensor = self.head(self.features(images))
        return scores


# Adding an architecture means adding its config class and one entry here.
BACKBONES: dict[type, Callable[..., nn.Module]] = {
    ScratchCnnConfig: ScratchCnn,
    ResNetConfig: ResNetTransfer,
    DilatedCnnConfig: DilatedCnn,
}


def model_config(config: Config, name: str) -> ModelConfig:
    """The settings of the model called ``name`` in ``config.models``."""
    try:
        return config.models[name]
    except KeyError:
        msg = f"unknown model {name!r}; the config defines {', '.join(config.models)}"
        raise ValueError(msg) from None


def build_model(config: Config, name: str) -> EmotionNet:
    """Build the named model: log-mel front-end, SpecAugment and its backbone."""
    settings = model_config(config, name)
    backbone = BACKBONES[type(settings)](settings, len(config.labels))
    return EmotionNet(LogMel(config.features), SpecAugment(config.augment), backbone)
