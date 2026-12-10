"""Typed configuration shared by every stage.

The values live in ``configs/*.yaml``; this module only declares their types
and invariants. Nothing here has a default, so a missing key fails loudly
instead of falling back to a number hidden in code. Relative paths are read
from the directory the commands run in, which is the repository root.
"""

from pathlib import Path
from typing import Annotated, Self

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    model_validator,
)

from voice_emotion.corpora import Corpus
from voice_emotion.emotions import Emotion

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


class Config(_ConfigModel):
    """Root of a ``configs/*.yaml`` file."""

    data: DataConfig
    features: FeatureConfig
    augment: AugmentConfig
    # Classes of the experiment. Their order defines the class indices.
    labels: Annotated[tuple[Emotion, ...], Field(min_length=2), AfterValidator(_no_repeats)]


def load_config(path: Path) -> Config:
    """Read and validate a YAML config. A missing, unknown or invalid key raises."""
    return Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
