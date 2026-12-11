import json
from pathlib import Path

import numpy as np
import pytest
import soundfile

from tests.conftest import tone
from voice_emotion.bundle import CARD_FILE, ModelBundle
from voice_emotion.config import (
    DilatedCnnConfig,
    ModelConfig,
    ResNetConfig,
    ScratchCnnConfig,
)
from voice_emotion.demo.analysis import (
    classify,
    load_models,
    model_title,
    read_recording,
    spectrogram_figure,
)


def test_models_come_best_validation_score_first(models: list[ModelBundle]) -> None:
    scores = [bundle.card.metrics.validation.uar for bundle in models]

    assert len(models) == 2
    assert scores == sorted(scores, reverse=True)


def test_a_folder_without_bundles_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "notes").mkdir()

    with pytest.raises(FileNotFoundError, match="no model bundle in"):
        load_models(tmp_path)


def test_networks_must_share_their_features(bundles_dir: Path) -> None:
    card_path = bundles_dir / "fold1" / CARD_FILE
    card = json.loads(card_path.read_text(encoding="utf-8"))
    card["config"]["features"]["n_mels"] = 32
    card_path.write_text(json.dumps(card), encoding="utf-8")

    with pytest.raises(ValueError, match="does not share the features and labels"):
        load_models(bundles_dir)


def test_a_recording_is_mixed_down_and_resampled(recording: Path) -> None:
    waveform = read_recording(recording, 16_000)

    assert waveform.shape == (32_000,)
    assert waveform.dtype == np.float32


@pytest.mark.parametrize(
    ("signal", "message"),
    [
        (tone(0.5, 16_000), "lasts 0.5 s. Speak for at least 1 s"),
        (tone(31.0, 16_000), "lasts 31 s. Keep it under 30 s"),
        (np.zeros(32_000, dtype=np.float32), "silent"),
    ],
)
def test_unusable_recordings_are_explained(
    tmp_path: Path, signal: np.ndarray, message: str
) -> None:
    path = tmp_path / "recording.wav"
    soundfile.write(path, signal, 16_000)

    with pytest.raises(ValueError, match=message):
        read_recording(path, 16_000)


def test_a_file_that_is_not_audio_is_explained(tmp_path: Path) -> None:
    path = tmp_path / "notes.wav"
    path.write_text("not audio", encoding="utf-8")

    with pytest.raises(ValueError, match="could not be read as audio"):
        read_recording(path, 16_000)


def test_classify_gives_one_verdict_per_network(models: list[ModelBundle]) -> None:
    features = models[0].card.config.features
    waveform = tone(2.0, features.sample_rate)

    analysis = classify(models, waveform)

    assert len(analysis.verdicts) == 2
    for verdict in analysis.verdicts:
        assert verdict.probabilities.sum() == pytest.approx(1.0, abs=1e-5)
        assert verdict.emotion == analysis.labels[int(verdict.probabilities.argmax())]
        assert verdict.confidence == pytest.approx(verdict.probabilities.max())
    # A short recording is shown as classified: centred in a 3 s window.
    assert analysis.waveform.shape == (features.clip_samples,)
    assert analysis.image.shape == (
        features.n_mels,
        1 + features.clip_samples // features.hop_samples,
    )
    assert analysis.recording_seconds == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("settings", "title"),
    [
        (
            ScratchCnnConfig(
                architecture="scratch_cnn", learning_rate=1e-3, channels=(4,), dropout=0
            ),
            "CNN from scratch",
        ),
        (
            ResNetConfig(
                architecture="resnet18", learning_rate=1e-3, pretrained=False, freeze_backbone=True
            ),
            "ResNet-18, frozen",
        ),
        (
            ResNetConfig(
                architecture="resnet18", learning_rate=1e-3, pretrained=False, freeze_backbone=False
            ),
            "ResNet-18, fine-tuned",
        ),
        (
            DilatedCnnConfig(
                architecture="dilated_cnn",
                learning_rate=1e-3,
                channels=4,
                dilations=(1,),
                dropout=0,
            ),
            "Dilated CNN",
        ),
    ],
)
def test_each_architecture_has_a_readable_title(settings: ModelConfig, title: str) -> None:
    assert model_title(settings) == title


@pytest.mark.parametrize(("seconds", "shown"), [(2.0, 3.0), (4.5, 4.5)])
def test_the_spectrogram_spans_the_audio_the_networks_received(
    models: list[ModelBundle], seconds: float, shown: float
) -> None:
    figure = spectrogram_figure(classify(models, tone(seconds, models[0].sample_rate)))

    wave, image, colourbar = figure.axes
    assert wave.get_xlim() == image.get_xlim() == pytest.approx((0, shown))
    assert [label.get_text() for label in image.get_yticklabels()] == [
        "250",
        "500",
        "1k",
        "2k",
        "4k",
    ]
    assert [label.get_text() for label in colourbar.get_yticklabels()] == ["quiet", "loud"]
