"""SpecAugment: hide random stripes of the log-mel image while training.

Park et al., "SpecAugment," Interspeech 2019. A network that cannot rely on one
band or one instant has to use the whole picture, which helps with the few
thousand clips we have. The random time shift, the other augmentation of
slide 17, is done on the waveform by the training data loader.
"""

import torch
from torch import Tensor, nn

from voice_emotion.config import AugmentConfig


def stripe_masks(batch: int, size: int, max_width: int, device: torch.device) -> Tensor:
    """One random stripe per image, as a boolean mask ``[batch, size]``.

    Each stripe has a width drawn uniformly from 0 to ``max_width`` (capped at
    ``size``) and a start that keeps it inside the image.
    """
    widths = torch.randint(0, min(max_width, size) + 1, (batch, 1), device=device)
    starts = (torch.rand(batch, 1, device=device) * (size - widths + 1)).floor()
    positions = torch.arange(size, device=device)
    return (positions >= starts) & (positions < starts + widths)


class SpecAugment(nn.Module):
    """Set frequency and time stripes of ``[batch, mels, frames]`` images to zero.

    Zero is the mean of a standardised image, so a hidden stripe carries no
    information. In evaluation mode the images pass through untouched.
    """

    def __init__(self, augment: AugmentConfig) -> None:
        super().__init__()
        self.augment = augment

    def forward(self, images: Tensor) -> Tensor:
        """Return masked copies in training mode and the input itself otherwise."""
        if not self.training:
            return images
        batch, mels, frames = images.shape
        hidden = torch.zeros_like(images, dtype=torch.bool)
        for _ in range(self.augment.freq_masks):
            bands = stripe_masks(batch, mels, self.augment.max_mel_bands, images.device)
            hidden |= bands[:, :, None]
        for _ in range(self.augment.time_masks):
            steps = stripe_masks(batch, frames, self.augment.max_frames, images.device)
            hidden |= steps[:, None, :]
        return images.masked_fill(hidden, 0)
