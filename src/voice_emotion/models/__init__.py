"""CNN architectures and the one function that builds any of them from the config."""

from collections.abc import Callable

from torch import nn

from voice_emotion.augment import SpecAugment
from voice_emotion.config import (
    Config,
    DilatedCnnConfig,
    ModelConfig,
    ResNetConfig,
    ScratchCnnConfig,
)
from voice_emotion.features import LogMel
from voice_emotion.models.dilated import DilatedCnn
from voice_emotion.models.network import EmotionNet
from voice_emotion.models.resnet import ResNetTransfer
from voice_emotion.models.scratch import ScratchCnn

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


__all__ = ["BACKBONES", "EmotionNet", "build_model", "model_config"]
