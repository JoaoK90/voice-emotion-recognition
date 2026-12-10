from pathlib import Path

import numpy as np
import pytest
import soundfile
from numpy.typing import NDArray

from voice_emotion.config import Config, ScratchCnnConfig, load_config
from voice_emotion.corpora import Corpus
from voice_emotion.data import prepare
from voice_emotion.training import runs
from voice_emotion.waveforms import cache_audio

DEFAULT_CONFIG = Path(__file__).parents[1] / "configs" / "default.yaml"
# The commit that runs record under the ``committed_tree`` fixture.
COMMIT = "9b4da54" + "0" * 33

# Real file names from each corpus. The files themselves stay empty: the data
# stage reads labels from names and never opens the audio.
RAVDESS_FILES = (
    "Actor_01/03-01-05-01-01-01-01.wav",  # anger
    "Actor_01/03-01-02-01-01-01-01.wav",  # calm, not one of the six labels
    "Actor_02/03-01-04-02-01-02-02.wav",  # sadness
)
CREMA_D_FILES = (
    "AudioWAV/1001_DFA_ANG_XX.wav",
    "AudioWAV/1002_IEO_HAP_LO.wav",
)
CREMA_D_DEMOGRAPHICS = """\
"ActorID","Age","Sex","Race","Ethnicity"
1001,51,"Male","Caucasian","Not Hispanic"
1002,21,"Female","Caucasian","Not Hispanic"
"""


@pytest.fixture
def default_config() -> Config:
    return load_config(DEFAULT_CONFIG)


@pytest.fixture
def tmp_config(default_config: Config, tmp_path: Path) -> Config:
    """The default config with every data path moved under ``tmp_path``."""
    data = default_config.data.model_copy(
        update={"root": tmp_path / "data", "folds_file": tmp_path / "splits" / "folds.csv"}
    )
    return default_config.model_copy(update={"data": data})


@pytest.fixture
def fake_corpora(tmp_config: Config) -> Config:
    """``tmp_config`` with both corpora laid out on disk as after a download."""
    raw = tmp_config.data.root / "raw"
    for corpus, names in (("ravdess", RAVDESS_FILES), ("crema_d", CREMA_D_FILES)):
        for name in names:
            path = raw / corpus / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    (raw / "crema_d" / "VideoDemographics.csv").write_text(CREMA_D_DEMOGRAPHICS, encoding="utf-8")
    return tmp_config


def tone(seconds: float, sample_rate: int, hz: float = 440.0) -> NDArray[np.float32]:
    """A sine at half of full scale, the stand-in for speech in signal tests."""
    t = np.arange(round(seconds * sample_rate)) / sample_rate
    return (0.5 * np.sin(2 * np.pi * hz * t)).astype(np.float32)


@pytest.fixture
def audio_corpora(fake_corpora: Config) -> Config:
    """``fake_corpora`` with real audio: RAVDESS at 48 kHz stereo, CREMA-D at 16 kHz mono.

    The clips have different lengths so tests can tell them apart.
    """
    raw = fake_corpora.data.root / "raw"
    for seconds, name in enumerate(RAVDESS_FILES, start=1):
        stereo = np.stack([tone(seconds, 48_000)] * 2, axis=1)
        soundfile.write(raw / "ravdess" / name, stereo, 48_000)
    for seconds, name in enumerate(CREMA_D_FILES, start=1):
        soundfile.write(raw / "crema_d" / name, tone(seconds + 0.5, 16_000), 16_000)
    prepare.make_folds(fake_corpora)
    return fake_corpora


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


@pytest.fixture
def committed_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make runs record ``COMMIT`` and a clean tree, whatever state this clone is in.

    Reports and bundles only use runs made from committed code.
    """
    monkeypatch.setattr(runs, "git_state", lambda: (COMMIT, False))
