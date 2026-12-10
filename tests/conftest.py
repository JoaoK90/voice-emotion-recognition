from pathlib import Path

import pytest

from voice_emotion.config import Config, load_config

DEFAULT_CONFIG = Path(__file__).parents[1] / "configs" / "default.yaml"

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
