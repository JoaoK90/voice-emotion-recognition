from pathlib import Path

import numpy as np
import pytest
import soundfile

from tests.conftest import tone
from voice_emotion.bundle import ModelBundle, save_bundle
from voice_emotion.config import Config
from voice_emotion.demo import load_models
from voice_emotion.training import train


@pytest.fixture
def bundles_dir(training_config: Config) -> Path:
    """Two bundles of the tiny model, from test folds 0 and 1."""
    folder = training_config.data.root.parent / "bundles"
    for run in train(training_config, "tiny", [0, 1]):
        save_bundle(run, folder / run.name[-5:])
    return folder


@pytest.fixture
def models(bundles_dir: Path) -> list[ModelBundle]:
    return load_models(bundles_dir)


@pytest.fixture
def recording(tmp_path: Path) -> Path:
    """A 2 s stereo WAV at 44.1 kHz, as a browser might send."""
    path = tmp_path / "recording.wav"
    signal = tone(2.0, 44_100, 300)
    soundfile.write(path, np.stack([signal, signal], axis=1), 44_100)
    return path
