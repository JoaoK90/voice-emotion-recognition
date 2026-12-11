"""What the demo computes, with no user interface: a recording in, verdicts and a figure out.

The page runs these steps in the order of the Motion Studio Space: read the
recording on the CPU, classify it in one short GPU call, then draw the
spectrogram figure on the CPU with matplotlib, in the colours of the page.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import soundfile
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from numpy.typing import NDArray

from voice_emotion.audio import Waveform, load_audio
from voice_emotion.bundle import CARD_FILE, MIN_SECONDS, ModelBundle, load_bundle
from voice_emotion.config import (
    DilatedCnnConfig,
    Emotion,
    FeatureConfig,
    ModelConfig,
    ResNetConfig,
    ScratchCnnConfig,
)
from voice_emotion.features import mel_band_centres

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


# The page font, so the axes match the text around them.
FONT = Path(__file__).parent / "assets" / "Inter.ttf"

PANEL = "#10182A"
INK_MUTED = "#BFC8DA"
RULE = "#2B354C"
WAVEFORM = "#8DBACB"
# Sequential, one hue: the quietest bands fade into the panel, the loudest turn light.
LOG_MEL_COLOURS = LinearSegmentedColormap.from_list(
    "log_mel", [PANEL, "#2A2550", "#5B46A6", "#A88BEF", "#F4F0FF"]
)
# Colour limits as percentiles of the image: padding silence sits at the bottom,
# and a few loud bins do not wash out the rest.
_IMAGE_PERCENTILES = (1, 99.5)
_FREQUENCY_TICKS = {250: "250", 500: "500", 1_000: "1k", 2_000: "2k", 4_000: "4k", 8_000: "8k"}
_FONT_SIZE = 9


@cache
def _font() -> str:
    font_manager.fontManager.addfont(FONT)
    return font_manager.FontProperties(fname=FONT).get_name()


def _style(axes: Axes) -> None:
    axes.set_facecolor(PANEL)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(RULE)
    axes.tick_params(colors=INK_MUTED, labelsize=_FONT_SIZE, length=3)
    texts = [axes.xaxis.label, axes.yaxis.label, *axes.get_xticklabels(), *axes.get_yticklabels()]
    for text in texts:
        text.set(color=INK_MUTED, fontsize=_FONT_SIZE, fontfamily=_font())


def spectrogram_figure(analysis: Analysis) -> Figure:
    """The waveform the networks received, above the log-mel image they classified."""
    features = analysis.features
    seconds = len(analysis.waveform) / features.sample_rate
    figure = Figure(
        figsize=(10, 3.6), facecolor=PANEL, layout=ConstrainedLayoutEngine(w_pad=0.1, h_pad=0.08)
    )
    wave_axes, image_axes = figure.subplots(
        2, 1, sharex=True, gridspec_kw={"height_ratios": [1, 3.4]}
    )
    time = np.arange(len(analysis.waveform)) / features.sample_rate
    peak = max(float(np.abs(analysis.waveform).max()), 1e-3)
    wave_axes.plot(time, analysis.waveform, color=WAVEFORM, linewidth=0.5)
    wave_axes.set_ylim(-1.1 * peak, 1.1 * peak)
    wave_axes.set_yticks([])
    wave_axes.set_ylabel("Wave")
    _style(wave_axes)
    wave_axes.spines["left"].set_visible(False)
    wave_axes.tick_params(axis="x", length=0)

    low, high = np.percentile(analysis.image, _IMAGE_PERCENTILES)
    frames = analysis.image.shape[1]
    image = image_axes.imshow(
        analysis.image,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap=LOG_MEL_COLOURS,
        vmin=low,
        vmax=high,
        extent=(0, frames * features.hop_samples / features.sample_rate, 0, features.n_mels),
    )
    centres = mel_band_centres(features.sample_rate, features.n_mels)
    shown = {hz: text for hz, text in _FREQUENCY_TICKS.items() if hz <= centres[-1]}
    positions = np.interp(list(shown), centres, np.arange(features.n_mels)) + 0.5
    image_axes.set_yticks(positions, list(shown.values()))
    image_axes.set_xlim(0, seconds)
    image_axes.set_xlabel("Time (s)")
    image_axes.set_ylabel("Frequency (Hz)")
    _style(image_axes)
    # Attached to both rows, so the waveform and the image keep the same width.
    colourbar = figure.colorbar(
        image, ax=[wave_axes, image_axes], fraction=0.025, pad=0.01, shrink=0.77, anchor=(0, 0)
    )
    colourbar.outline.set_visible(False)
    colourbar.set_ticks([low, high], labels=["quiet", "loud"])
    _style(colourbar.ax)
    colourbar.ax.tick_params(length=0)
    return figure
