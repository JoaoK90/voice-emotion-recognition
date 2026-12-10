import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.conftest import COMMIT, tone
from voice_emotion.bundle import CARD_FILE, choose_run, load_bundle, save_bundle
from voice_emotion.config import Config
from voice_emotion.models import build_model
from voice_emotion.training import train
from voice_emotion.training.runs import WEIGHTS_FILE

pytestmark = pytest.mark.usefixtures("committed_tree")


@pytest.fixture
def run_folder(training_config: Config) -> Path:
    (folder,) = train(training_config, "tiny", [0])
    return folder


def test_a_bundle_rebuilds_the_trained_network(run_folder: Path, tmp_path: Path) -> None:
    bundle = load_bundle(save_bundle(run_folder, tmp_path / "bundle")).to("cpu")

    trained = build_model(bundle.card.config, "tiny").eval()
    trained.load_state_dict(torch.load(run_folder / WEIGHTS_FILE, weights_only=True))
    waveform = tone(3.0, bundle.sample_rate)
    with torch.no_grad():
        expected = trained(torch.from_numpy(waveform)[None]).softmax(dim=1)[0].numpy()
    np.testing.assert_allclose(bundle.predict(waveform).probabilities, expected, rtol=1e-5)


def test_the_card_says_where_the_weights_come_from(
    run_folder: Path, training_config: Config, tmp_path: Path
) -> None:
    folder = save_bundle(run_folder, tmp_path / "bundle")

    card = json.loads((folder / CARD_FILE).read_text(encoding="utf-8"))
    assert card["model"] == "tiny"
    assert card["config"]["labels"] == [str(label) for label in training_config.labels]
    assert card["run"]["test_fold"] == 0
    assert card["run"]["git_commit"] == COMMIT
    assert set(card["metrics"]) == {"labels", "validation", "test"}


def test_save_bundle_refuses_to_overwrite_and_leaves_nothing_half_written(
    run_folder: Path, tmp_path: Path
) -> None:
    taken = tmp_path / "taken"
    taken.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        save_bundle(run_folder, taken)

    (run_folder / WEIGHTS_FILE).unlink()
    with pytest.raises(FileNotFoundError):
        save_bundle(run_folder, tmp_path / "bundles" / "new")
    assert list((tmp_path / "bundles").iterdir()) == []


@pytest.mark.parametrize("seconds", [1.0, 3.0, 4.5])
def test_predict_gives_one_probability_per_label_and_the_log_mel_image(
    run_folder: Path, tmp_path: Path, seconds: float
) -> None:
    bundle = load_bundle(save_bundle(run_folder, tmp_path / "bundle"))
    features = bundle.card.config.features
    waveform = tone(seconds, bundle.sample_rate)

    prediction = bundle.predict(waveform)

    assert prediction.probabilities.shape == (len(bundle.labels),)
    assert prediction.probabilities.sum() == pytest.approx(1.0, abs=1e-5)
    # Up to 3 s the image shows the padded window; beyond, the whole recording.
    shown = max(len(waveform), features.clip_samples)
    assert prediction.waveform.shape == (shown,)
    assert prediction.image.shape == (features.n_mels, 1 + shown // features.hop_samples)


@pytest.mark.parametrize(
    ("waveform", "message"),
    [
        (np.zeros(8_000, dtype=np.float32), "need at least 1 s"),
        (np.zeros((16_000, 2), dtype=np.float32), "expected a mono waveform"),
    ],
)
def test_predict_refuses_audio_it_cannot_classify(
    run_folder: Path, tmp_path: Path, waveform: np.ndarray, message: str
) -> None:
    bundle = load_bundle(save_bundle(run_folder, tmp_path / "bundle"))

    with pytest.raises(ValueError, match=message):
        bundle.predict(waveform)


def test_choose_run_picks_the_best_validation_score_never_the_test_one(
    training_config: Config,
) -> None:
    folders = train(training_config, "tiny", [0, 1, 2])
    scores = {
        folder: json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        for folder in folders
    }

    chosen = choose_run(training_config.training.runs_dir, "tiny")

    best = max(folders, key=lambda folder: scores[folder]["validation"]["uar"])
    assert chosen.folder == best


def test_choose_run_names_a_model_without_runs(training_config: Config) -> None:
    train(training_config, "tiny", [0])

    with pytest.raises(ValueError, match="no finished clean run of m1"):
        choose_run(training_config.training.runs_dir, "m1")
