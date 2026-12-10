"""What the demo computes, with no user interface: a recording in, verdicts and an image out.

The page runs these steps in the order of the Motion Studio Space: read the
recording on the CPU, classify it in one short GPU call, then draw on the CPU.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile
from numpy.typing import NDArray

from voice_emotion.audio import Waveform, load_audio
from voice_emotion.bundle import CARD_FILE, MIN_SECONDS, ModelBundle, load_bundle
from voice_emotion.config import (
    DilatedCnnConfig,
    FeatureConfig,
    ModelConfig,
    ResNetConfig,
    ScratchCnnConfig,
)
from voice_emotion.emotions import Emotion

# Longer recordings would hold the shared GPU for longer than a demo needs.
MAX_SECONDS = 30.0
# A peak below -60 dBFS means the microphone sent silence.
_SILENT_PEAK = 1e-3


@dataclass(frozen=True)
class Verdict:
    """What one network makes of the recording."""

    title: str
    probabilities: NDArray[np.float32]
    emotion: Emotion

    @property
    def confidence(self) -> float:
        """Probability of the chosen emotion."""
        return float(self.probabilities.max())


@dataclass(frozen=True)
class Analysis:
    """Everything the page shows about one recording."""

    features: FeatureConfig
    labels: tuple[Emotion, ...]
    # Best network first, as returned by :func:`load_models`.
    verdicts: tuple[Verdict, ...]
    # The waveform the image was computed from, and the image itself.
    waveform: Waveform
    image: NDArray[np.float32]
    recording_seconds: float


def model_title(settings: ModelConfig) -> str:
    """How the page names a network."""
    match settings:
        case ScratchCnnConfig():
            return "CNN from scratch"
        case ResNetConfig(freeze_backbone=True):
            return "ResNet-18, frozen"
        case ResNetConfig():
            return "ResNet-18, fine-tuned"
        case DilatedCnnConfig():
            return "Dilated CNN"


def load_models(folder: Path) -> list[ModelBundle]:
    """Every bundle in the subfolders of ``folder``, best validation UAR first.

    The networks must share their features and labels, so that one image and
    one set of bars describe them all.
    """
    paths = sorted(path for path in folder.iterdir() if (path / CARD_FILE).exists())
    if not paths:
        msg = f"no model bundle in {folder}; write one with `voice-emotion bundle`"
        raise FileNotFoundError(msg)
    bundles = sorted(
        (load_bundle(path) for path in paths),
        key=lambda bundle: bundle.card.metrics.validation.uar,
        reverse=True,
    )
    first = bundles[0].card
    for bundle in bundles[1:]:
        if (bundle.card.config.features, bundle.labels) != (
            first.config.features,
            bundles[0].labels,
        ):
            msg = f"{bundle.card.model} does not share the features and labels of {first.model}"
            raise ValueError(msg)
    return bundles


def read_recording(path: Path, sample_rate: int) -> Waveform:
    """Load a recording for the networks, or say in plain words why it cannot be used."""
    try:
        waveform = load_audio(path, sample_rate)
    except soundfile.LibsndfileError as error:
        msg = "The file could not be read as audio. Try a WAV, FLAC or MP3 file."
        raise ValueError(msg) from error
    seconds = len(waveform) / sample_rate
    if seconds < MIN_SECONDS:
        msg = f"The recording lasts {seconds:.1f} s. Speak for at least {MIN_SECONDS:g} s."
        raise ValueError(msg)
    if seconds > MAX_SECONDS:
        msg = f"The recording lasts {seconds:.0f} s. Keep it under {MAX_SECONDS:g} s."
        raise ValueError(msg)
    if np.abs(waveform).max() < _SILENT_PEAK:
        msg = "The recording is silent. Check that the browser can use your microphone."
        raise ValueError(msg)
    return waveform


def classify(models: Sequence[ModelBundle], waveform: Waveform) -> Analysis:
    """Run every network on the recording."""
    predictions = [bundle.predict(waveform) for bundle in models]
    labels = models[0].labels
    verdicts = tuple(
        Verdict(
            title=model_title(bundle.card.config.models[bundle.card.model]),
            probabilities=prediction.probabilities,
            emotion=labels[int(prediction.probabilities.argmax())],
        )
        for bundle, prediction in zip(models, predictions, strict=True)
    )
    features = models[0].card.config.features
    return Analysis(
        features=features,
        labels=labels,
        verdicts=verdicts,
        waveform=predictions[0].waveform,
        image=predictions[0].image,
        recording_seconds=len(waveform) / features.sample_rate,
    )
