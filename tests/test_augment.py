import pytest
import torch

from voice_emotion.augment import SpecAugment, stripe_masks
from voice_emotion.config import AugmentConfig, Config


@pytest.fixture
def images() -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(16, 64, 301) + 5  # no value is zero before masking


def test_evaluation_mode_returns_the_images_untouched(
    default_config: Config, images: torch.Tensor
) -> None:
    augment = SpecAugment(default_config.augment).eval()

    assert augment(images) is images


def test_training_mode_hides_whole_stripes(default_config: Config, images: torch.Tensor) -> None:
    augment = SpecAugment(default_config.augment).train()

    hidden = augment(images) == 0

    assert hidden.any()
    # A hidden cell lies on a fully hidden mel band or a fully hidden frame.
    stripes = hidden.all(dim=2, keepdim=True) | hidden.all(dim=1, keepdim=True)
    assert torch.equal(hidden, hidden & stripes)


def test_stripes_respect_the_configured_widths(images: torch.Tensor) -> None:
    augment = SpecAugment(
        AugmentConfig(freq_masks=1, max_mel_bands=8, time_masks=1, max_frames=30)
    ).train()

    hidden = augment(images) == 0

    assert hidden.all(dim=2).sum(dim=1).max() <= 8
    assert hidden.all(dim=1).sum(dim=1).max() <= 30


def test_zero_masks_leave_the_images_unchanged(images: torch.Tensor) -> None:
    augment = SpecAugment(
        AugmentConfig(freq_masks=0, max_mel_bands=8, time_masks=0, max_frames=30)
    ).train()

    torch.testing.assert_close(augment(images), images)


def test_a_stripe_never_leaves_the_image() -> None:
    torch.manual_seed(1)

    masks = stripe_masks(batch=1_000, size=10, max_width=50, device=torch.device("cpu"))

    widths = masks.sum(dim=1)
    assert widths.max() == 10
    assert widths.min() == 0
    # Each stripe is one contiguous run of hidden positions.
    assert ((masks[:, 1:].int() - masks[:, :-1].int()) == 1).sum(dim=1).max() <= 1
