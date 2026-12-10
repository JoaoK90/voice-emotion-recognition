import librosa
import numpy as np
import pytest
import torch

from tests.conftest import tone
from voice_emotion.config import Config, FeatureConfig
from voice_emotion.features import LogMel, mel_band_centres, mel_filterbank


@pytest.fixture
def features(default_config: Config) -> FeatureConfig:
    return default_config.features


@pytest.fixture
def speech_like() -> torch.Tensor:
    """Two different 3 s signals with energy in every mel band: a chord over faint noise, and noise.

    Pure tones would leave bands below the decibel floor, where neither
    loudness invariance nor a close match with float64 librosa can hold.
    """
    rng = np.random.default_rng(0)
    chord = tone(3, 16_000, 220) + tone(3, 16_000, 1_250) + tone(3, 16_000, 4_100)
    noise = rng.uniform(-0.5, 0.5, (2, 48_000)).astype(np.float32)
    return torch.from_numpy(np.stack([chord + 0.01 * noise[0], noise[1]]))


def test_a_three_second_clip_gives_the_training_image_shape(
    features: FeatureConfig, speech_like: torch.Tensor
) -> None:
    images = LogMel(features)(speech_like)

    assert images.shape == (2, *features.input_shape)
    assert images.dtype == torch.float32


@pytest.mark.parametrize(("seconds", "frames"), [(1.0, 101), (2.345, 235), (7.0, 701)])
def test_any_duration_gives_one_frame_per_hop(
    features: FeatureConfig, seconds: float, frames: int
) -> None:
    waveform = torch.from_numpy(tone(seconds, 16_000))[None]

    assert LogMel(features)(waveform).shape == (1, 64, frames)


def test_filterbank_matches_librosa(features: FeatureConfig) -> None:
    ours = mel_filterbank(features.sample_rate, features.window_samples, features.n_mels)
    reference = librosa.filters.mel(
        sr=features.sample_rate, n_fft=features.window_samples, n_mels=features.n_mels
    )

    np.testing.assert_allclose(ours, reference, rtol=1e-4, atol=1e-7)


def test_band_centres_match_librosa(features: FeatureConfig) -> None:
    ours = mel_band_centres(features.sample_rate, features.n_mels)
    edges = librosa.mel_frequencies(features.n_mels + 2, fmax=features.sample_rate / 2)

    np.testing.assert_allclose(ours, edges[1:-1], rtol=1e-9)


def test_images_match_a_librosa_reference(
    features: FeatureConfig, speech_like: torch.Tensor
) -> None:
    images = LogMel(features)(speech_like).numpy()

    for image, waveform in zip(images, speech_like.numpy(), strict=True):
        power = librosa.feature.melspectrogram(
            y=waveform,
            sr=features.sample_rate,
            n_fft=features.window_samples,
            hop_length=features.hop_samples,
            n_mels=features.n_mels,
            center=True,
            pad_mode="reflect",
        )
        decibels = librosa.power_to_db(power, ref=1.0, amin=1e-10, top_db=None)
        reference = (decibels - decibels.mean()) / decibels.std(ddof=1)
        np.testing.assert_allclose(image, reference, atol=1e-3)


def test_images_are_standardised_one_by_one(
    features: FeatureConfig, speech_like: torch.Tensor
) -> None:
    images = LogMel(features)(speech_like)

    torch.testing.assert_close(images.mean(dim=(1, 2)), torch.zeros(2), atol=1e-5, rtol=0)
    torch.testing.assert_close(images.std(dim=(1, 2)), torch.ones(2), atol=1e-5, rtol=0)


def test_loudness_does_not_change_the_image(
    features: FeatureConfig, speech_like: torch.Tensor
) -> None:
    log_mel = LogMel(features)

    torch.testing.assert_close(log_mel(0.1 * speech_like), log_mel(speech_like), atol=1e-4, rtol=0)


def test_silence_gives_a_finite_image(features: FeatureConfig) -> None:
    image = LogMel(features)(torch.zeros(1, 16_000))

    assert torch.isfinite(image).all()


def test_the_layer_saves_no_state(features: FeatureConfig) -> None:
    log_mel = LogMel(features)

    assert log_mel.state_dict() == {}
    assert list(log_mel.parameters()) == []


def test_images_stay_float32_under_mixed_precision(
    features: FeatureConfig, speech_like: torch.Tensor
) -> None:
    with torch.autocast("cpu", dtype=torch.bfloat16):
        images = LogMel(features)(speech_like)

    assert images.dtype == torch.float32
