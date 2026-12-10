"""The full model: waveform in, class scores out."""

from torch import Tensor, nn

from voice_emotion.augment import SpecAugment
from voice_emotion.features import LogMel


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
