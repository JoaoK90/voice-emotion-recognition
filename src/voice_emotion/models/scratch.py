"""Model 1: a CNN trained from scratch (slide 17)."""

import itertools

from torch import Tensor, nn

from voice_emotion.config import ScratchCnnConfig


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
