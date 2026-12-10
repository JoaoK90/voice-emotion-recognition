import numpy as np
import pytest
import soundfile

from tests.conftest import tone
from voice_emotion.config import Config, ScratchCnnConfig
from voice_emotion.corpora import Corpus
from voice_emotion.data import prepare
from voice_emotion.waveforms import cache_audio

# RAVDESS emotion codes of the six labels, each voiced by its own pitch so a
# tiny network can tell them apart.
_EMOTION_PITCHES = {"01": 200, "03": 400, "04": 800, "05": 1_600, "06": 3_200, "07": 6_400}


@pytest.fixture
def training_config(tmp_config: Config) -> Config:
    """24 RAVDESS actors with one 1 s clip per emotion, cached, and a fast CPU setup."""
    root = tmp_config.data.root / "raw" / "ravdess"
    rng = np.random.default_rng(0)
    for actor in range(1, 25):
        folder = root / f"Actor_{actor:02d}"
        folder.mkdir(parents=True)
        for code, pitch in _EMOTION_PITCHES.items():
            noise = rng.uniform(-0.05, 0.05, 16_000).astype(np.float32)
            soundfile.write(
                folder / f"03-01-{code}-01-01-01-{actor:02d}.wav",
                tone(1.0, 16_000, pitch) + noise,
                16_000,
            )
    config = tmp_config.model_copy(
        update={
            "data": tmp_config.data.model_copy(update={"corpora": (Corpus.RAVDESS,)}),
            "training": tmp_config.training.model_copy(
                update={
                    "device": "cpu",
                    "mixed_precision": False,
                    "batch_size": 16,
                    "max_epochs": 2,
                    "runs_dir": tmp_config.data.root.parent / "runs",
                }
            ),
            "models": {
                "tiny": ScratchCnnConfig(
                    architecture="scratch_cnn", learning_rate=3e-3, channels=(4, 8), dropout=0.0
                )
            },
        }
    )
    prepare.make_folds(config)
    cache_audio(config)
    return config
