"""Model 2: transfer learning from ResNet-18 trained on ImageNet (slide 18)."""

from typing import Self

from torch import Tensor, nn
from torchvision.models import ResNet18_Weights, resnet18

from voice_emotion.config import ResNetConfig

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
