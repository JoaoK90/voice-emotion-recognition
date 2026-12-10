"""Model 3: a CNN with dilated convolutions along time (slide 19)."""

from torch import Tensor, nn

from voice_emotion.config import DilatedCnnConfig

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
