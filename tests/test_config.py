from pathlib import Path

import pytest
from pydantic import ValidationError

from voice_emotion.config import Config, FeatureConfig, load_config
from voice_emotion.emotions import Emotion

DEFAULT_CONFIG = Path(__file__).parents[1] / "configs" / "default.yaml"

SLIDE_FEATURES: dict[str, object] = {
    "sample_rate": 16_000,
    "clip_ms": 3_000,
    "window_ms": 25,
    "hop_ms": 10,
    "n_mels": 64,
}


def test_default_config_matches_the_slide_contract() -> None:
    features = load_config(DEFAULT_CONFIG).features

    assert features.input_shape == (64, 301)
    assert (features.clip_samples, features.window_samples, features.hop_samples) == (
        48_000,
        400,
        160,
    )


def test_default_labels_are_the_six_shared_emotions_in_index_order() -> None:
    assert load_config(DEFAULT_CONFIG).labels == (
        Emotion.ANGER,
        Emotion.DISGUST,
        Emotion.FEAR,
        Emotion.HAPPINESS,
        Emotion.NEUTRAL,
        Emotion.SADNESS,
    )


@pytest.mark.parametrize(
    ("override", "error"),
    [
        pytest.param({"hop_ms": 30}, "hop_ms <= window_ms <= clip_ms", id="hop longer than window"),
        pytest.param({"window_ms": 4_000}, "hop_ms <= window_ms", id="window longer than clip"),
        pytest.param({"sample_rate": 22_050}, "not a whole number of samples", id="partial sample"),
        pytest.param({"hop_ms": 10.5}, "fractional part", id="fractional milliseconds"),
        pytest.param({"n_mels": 0}, "greater than 0", id="no mel bands"),
        pytest.param({"f_max": 8_000}, "Extra inputs are not permitted", id="unknown key"),
    ],
)
def test_feature_config_rejects_inconsistent_values(
    override: dict[str, object], error: str
) -> None:
    with pytest.raises(ValidationError, match=error):
        FeatureConfig.model_validate(SLIDE_FEATURES | override)


@pytest.mark.parametrize(
    ("labels", "error"),
    [
        pytest.param(["anger", "boredom"], "Input should be", id="unknown emotion"),
        pytest.param(["anger", "anger"], "must not repeat", id="repeated emotion"),
        pytest.param(["anger"], "at least 2 items", id="single class"),
    ],
)
def test_config_rejects_invalid_labels(labels: list[str], error: str) -> None:
    with pytest.raises(ValidationError, match=error):
        Config.model_validate({"features": SLIDE_FEATURES, "labels": labels})


def test_load_config_names_a_missing_section(tmp_path: Path) -> None:
    path = tmp_path / "partial.yaml"
    path.write_text("labels: [anger, sadness]\n", encoding="utf-8")

    with pytest.raises(ValidationError, match="features"):
        load_config(path)
