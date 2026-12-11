import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from voice_emotion import cli
from voice_emotion.audio import open_store
from voice_emotion.clips import list_clips, speaker_folds
from voice_emotion.config import Config, TrainingConfig, load_config
from voice_emotion.corpora import read_table
from voice_emotion.evaluation import EpochLog, PredictedClip, Predictions
from voice_emotion.models import build_model
from voice_emotion.training import (
    ClipDataset,
    best_epoch,
    class_weights,
    fit,
    predict,
    resolve_device,
    train,
)


@pytest.fixture
def cpu_training(default_config: Config) -> TrainingConfig:
    return default_config.training.model_copy(
        update={"device": "cpu", "mixed_precision": False, "max_epochs": 30, "patience": 3}
    )


def _separable(n: int = 64) -> DataLoader[tuple[torch.Tensor, int]]:
    """Two classes that the sign of the first input value separates."""
    generator = torch.Generator().manual_seed(0)
    inputs = torch.randn(n, 4, generator=generator)
    targets = (inputs[:, 0] > 0).long()
    return DataLoader(TensorDataset(inputs, targets), batch_size=16)  # type: ignore[arg-type]


def test_class_weights_are_inverse_frequencies_that_average_to_one() -> None:
    weights = class_weights(np.array([0, 0, 0, 1]), n_classes=2)

    torch.testing.assert_close(weights, torch.tensor([4 / 6, 4 / 2]))
    assert float((weights[torch.tensor([0, 0, 0, 1])]).mean()) == pytest.approx(1)


def test_class_weights_refuse_a_class_without_clips() -> None:
    with pytest.raises(ValueError, match=r"classes \[1\] have no training clip"):
        class_weights(np.array([0, 2]), n_classes=3)


def test_predictions_loss_is_the_mean_cross_entropy() -> None:
    predictions = Predictions(
        np.array([[0.5, 0.5], [0.25, 0.75]], dtype=np.float32), np.array([0, 1])
    )

    assert predictions.loss == pytest.approx(-(np.log(0.5) + np.log(0.75)) / 2)
    np.testing.assert_array_equal(predictions.predicted, [0, 1])


def test_fit_learns_a_separable_problem_and_keeps_the_best_epoch(
    cpu_training: TrainingConfig,
) -> None:
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    batches = _separable()

    history = fit(model, batches, batches, 0.1, torch.ones(2), cpu_training)

    best = best_epoch(history)
    assert best.validation_uar > 0.9
    kept = predict(model, batches, torch.device("cpu"), cpu_training)
    assert (kept.predicted == kept.targets).mean() == pytest.approx(best.validation_uar, abs=0.05)


def test_fit_stops_after_patience_epochs_without_progress(cpu_training: TrainingConfig) -> None:
    model = nn.Linear(4, 2)

    # A zero learning rate never improves on the first epoch.
    history = fit(model, _separable(), _separable(), 0.0, torch.ones(2), cpu_training)

    assert [row.epoch for row in history] == [1, 2, 3, 4]
    assert best_epoch(history).epoch == 1


def test_a_run_writes_every_file_of_its_folder(training_config: Config) -> None:
    (folder,) = train(training_config, "tiny", [2])

    assert sorted(path.name for path in folder.iterdir()) == [
        "config.yaml",
        "history.csv",
        "metrics.json",
        "predictions.csv",
        "probabilities.npy",
        "run.json",
        "weights.pt",
    ]
    assert folder.name.endswith("-tiny-fold2")
    assert load_config(folder / "config.yaml") == training_config


def test_a_run_records_its_split_and_scores(training_config: Config) -> None:
    (folder,) = train(training_config, "tiny", [0])

    info = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    predictions = read_table(folder / "predictions.csv", PredictedClip)
    assert (info["test_fold"], info["validation_fold"]) == (0, 1)
    assert info["train_clips"] + info["validation_clips"] + info["test_clips"] == 144
    assert len(info["git_commit"]) == 40
    assert len(read_table(folder / "history.csv", EpochLog)) == 2
    assert len(predictions) == info["test_clips"]
    assert np.load(folder / "probabilities.npy").shape == (info["test_clips"], 6)
    assert sum(map(sum, metrics["test"]["confusion"])) == info["test_clips"]
    assert metrics["labels"] == [str(label) for label in training_config.labels]


def test_test_speakers_are_never_seen_in_training(training_config: Config) -> None:
    (folder,) = train(training_config, "tiny", [3])

    test_speakers = {clip.speaker for clip in read_table(folder / "predictions.csv", PredictedClip)}
    assert {speaker_folds(training_config)[speaker] for speaker in test_speakers} == {3}


def test_saved_weights_reload_into_a_fresh_model(training_config: Config) -> None:
    (folder,) = train(training_config, "tiny", [1])
    model = build_model(training_config, "tiny")

    model.load_state_dict(torch.load(folder / "weights.pt", weights_only=True))


def test_the_same_seed_trains_the_same_weights(training_config: Config, tmp_path: Path) -> None:
    # A second runs folder, because two runs started in the same second share a name.
    again = training_config.model_copy(
        update={"training": training_config.training.model_copy(update={"runs_dir": tmp_path})}
    )
    folders = [train(config, "tiny", [0])[0] for config in (training_config, again)]

    first, second = (torch.load(folder / "weights.pt", weights_only=True) for folder in folders)
    assert first.keys() == second.keys()
    assert all(torch.equal(first[name], second[name]) for name in first)


def test_train_command_runs_the_requested_folds(training_config: Config) -> None:
    path = training_config.data.root.parent / "config.yaml"
    path.write_text(yaml.safe_dump(training_config.model_dump(mode="json")), encoding="utf-8")

    cli.main(["train", "--config", str(path), "--model", "tiny", "--folds", "0", "4"])

    names = sorted(folder.name[-5:] for folder in training_config.training.runs_dir.iterdir())
    assert names == ["fold0", "fold4"]


def test_train_names_an_unknown_model_before_reading_data(training_config: Config) -> None:
    with pytest.raises(ValueError, match="unknown model 'm1'; the config defines tiny"):
        train(training_config, "m1", [0])


def test_a_missing_gpu_is_an_error(
    training_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    training = training_config.training.model_copy(update={"device": "cuda"})

    with pytest.raises(RuntimeError, match="sees no GPU"):
        resolve_device(training)


def test_training_clips_shift_in_time_and_evaluation_clips_do_not(
    training_config: Config,
) -> None:
    clips = list_clips(training_config)[:1]
    store = open_store(training_config)
    shifted = ClipDataset(store, clips, training_config.labels, 48_000, random_shift=True)
    centred = ClipDataset(store, clips, training_config.labels, 48_000, random_shift=False)

    torch.manual_seed(0)
    assert not torch.equal(shifted[0][0], shifted[0][0])
    assert torch.equal(centred[0][0], centred[0][0])
    # A 1 s clip centred in 3 s starts after 1 s of silence.
    assert centred[0][0][:16_000].abs().max() == 0
    assert centred[0][0][16_000:32_000].abs().max() > 0
