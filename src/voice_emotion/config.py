"""Shared vocabulary and the typed configuration of every stage.

``Emotion`` and ``Corpus`` are the names every other module uses. Each corpus
spells its labels its own way ("05" in RAVDESS, "ANG" in CREMA-D), and the
corpus readers translate those codes into ``Emotion`` members. Which members an
experiment uses is decided by ``labels`` in the config.

The config values live in ``configs/*.yaml``; this module only declares their
types and invariants. Nothing here has a default, so a missing key fails loudly
instead of falling back to a number hidden in code. Relative paths are read
from the directory the commands run in, which is the repository root.
"""

from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)


class Emotion(StrEnum):
    """Every emotion that a supported corpus can express."""

    ANGER = "anger"
    CALM = "calm"
    DISGUST = "disgust"
    FEAR = "fear"
    HAPPINESS = "happiness"
    NEUTRAL = "neutral"
    SADNESS = "sadness"
    SURPRISE = "surprise"


class Corpus(StrEnum):
    """Public speech emotion corpora that the project can read."""

    CREMA_D = "crema_d"
    RAVDESS = "ravdess"


_MS_PER_SECOND = 1000


def _no_repeats[T](items: tuple[T, ...]) -> tuple[T, ...]:
    if len(set(items)) < len(items):
        msg = "entries must not repeat"
        raise ValueError(msg)
    return items


class _ConfigModel(BaseModel):
    """Immutable, and an unknown key is an error instead of being ignored."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class DataConfig(_ConfigModel):
    """Where the corpora are stored and how their speakers are split into folds."""

    # Downloads and derived tables. Git ignores this folder.
    root: Path
    corpora: Annotated[tuple[Corpus, ...], Field(min_length=1), AfterValidator(_no_repeats)]
    # Which fold each speaker belongs to. This file is committed.
    folds_file: Path
    n_folds: Annotated[int, Field(ge=3)]
    seed: int


class FeatureConfig(_ConfigModel):
    """Waveform to log-mel contract (slide 9), shared by training and the exported model.

    Durations are whole milliseconds, and each one must also be a whole number
    of samples, so every conversion below is exact.
    """

    sample_rate: PositiveInt
    clip_ms: PositiveInt
    window_ms: PositiveInt
    hop_ms: PositiveInt
    n_mels: PositiveInt

    @model_validator(mode="after")
    def _check_durations(self) -> Self:
        durations = {"clip_ms": self.clip_ms, "window_ms": self.window_ms, "hop_ms": self.hop_ms}
        for name, duration_ms in durations.items():
            if duration_ms * self.sample_rate % _MS_PER_SECOND:
                msg = (
                    f"{name}={duration_ms} is not a whole number of samples "
                    f"at {self.sample_rate} Hz"
                )
                raise ValueError(msg)
        if not self.hop_ms <= self.window_ms <= self.clip_ms:
            msg = "expected hop_ms <= window_ms <= clip_ms"
            raise ValueError(msg)
        return self

    def _to_samples(self, duration_ms: int) -> int:
        return duration_ms * self.sample_rate // _MS_PER_SECOND

    @property
    def clip_samples(self) -> int:
        """Length that every training clip is cropped or padded to."""
        return self._to_samples(self.clip_ms)

    @property
    def window_samples(self) -> int:
        """STFT frame length, which is also the FFT size."""
        return self._to_samples(self.window_ms)

    @property
    def hop_samples(self) -> int:
        """Step between consecutive STFT frames."""
        return self._to_samples(self.hop_ms)

    @property
    def input_shape(self) -> tuple[int, int]:
        """Mel bands x frames of one training clip, with frames centred on their hop."""
        return self.n_mels, 1 + self.clip_samples // self.hop_samples


class AugmentConfig(_ConfigModel):
    """SpecAugment, applied to the log-mel image during training only (slide 17).

    Each mask hides a stripe of random width, from zero up to the given maximum.
    """

    freq_masks: NonNegativeInt
    max_mel_bands: PositiveInt
    time_masks: NonNegativeInt
    max_frames: PositiveInt


class TrainingConfig(_ConfigModel):
    """The one training loop that every model goes through."""

    # "cuda" fails loudly when no GPU is visible instead of silently using the CPU.
    device: Literal["cuda", "cpu"]
    # bfloat16 for the convolutions; the log-mel layer always runs in float32.
    mixed_precision: bool
    batch_size: PositiveInt
    max_epochs: PositiveInt
    # Stop after this many epochs without a better validation UAR.
    patience: PositiveInt
    weight_decay: NonNegativeFloat
    # Weigh the loss of each class by the inverse of its frequency in training.
    balance_classes: bool
    seed: int
    # Every run writes a folder here. Git ignores it.
    runs_dir: Path


class _ModelConfig(_ConfigModel):
    learning_rate: PositiveFloat

    def without_downloads(self) -> Self:
        """The same settings for a network whose weights are loaded from a file.

        Only a pretrained backbone fetches anything while it is built.
        """
        return self


class ScratchCnnConfig(_ModelConfig):
    """Model 1 (slide 17): blocks of two 3x3 convolutions and a 2x2 max-pooling."""

    architecture: Literal["scratch_cnn"]
    # Output channels of each block. Slide 17 uses four: 32, 64, 128, 256.
    channels: Annotated[tuple[PositiveInt, ...], Field(min_length=1)]
    dropout: Annotated[float, Field(ge=0, lt=1)]


class ResNetConfig(_ModelConfig):
    """Model 2 (slide 18): ResNet-18 with a new head for our classes."""

    architecture: Literal["resnet18"]
    # Start from the ImageNet weights. Tests turn this off to avoid a download.
    pretrained: bool
    # Train only the new head (slide 18), or fine-tune the whole network.
    freeze_backbone: bool

    def without_downloads(self) -> Self:
        """Skip the ImageNet download: the saved weights replace it anyway."""
        return self.model_copy(update={"pretrained": False})


class DilatedCnnConfig(_ModelConfig):
    """Model 3 (slide 19): dilated convolutions along time, no pooling in time."""

    architecture: Literal["dilated_cnn"]
    channels: PositiveInt
    # One residual block per rate. 1, 2, 4, 8, 16, 32 see about 1.3 s.
    dilations: Annotated[tuple[PositiveInt, ...], Field(min_length=1)]
    dropout: Annotated[float, Field(ge=0, lt=1)]


ModelConfig = ScratchCnnConfig | ResNetConfig | DilatedCnnConfig


class Config(_ConfigModel):
    """Root of a ``configs/*.yaml`` file."""

    data: DataConfig
    features: FeatureConfig
    augment: AugmentConfig
    training: TrainingConfig
    # The models that ``voice-emotion train --model NAME`` can train, by name.
    models: Annotated[
        dict[str, Annotated[ModelConfig, Field(discriminator="architecture")]],
        Field(min_length=1),
    ]
    # Classes of the experiment. Their order defines the class indices.
    labels: Annotated[tuple[Emotion, ...], Field(min_length=2), AfterValidator(_no_repeats)]


def load_config(path: Path) -> Config:
    """Read and validate a YAML config. A missing, unknown or invalid key raises."""
    return Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
