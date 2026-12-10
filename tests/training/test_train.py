import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from voice_emotion import cli
from voice_emotion.config import Config, load_config
from voice_emotion.data.prepare import list_clips, speaker_folds
from voice_emotion.data.records import read_table
from voice_emotion.models import build_model
from voice_emotion.training import resolve_device, train
from voice_emotion.training.dataset import ClipDataset
from voice_emotion.training.loop import EpochLog
from voice_emotion.training.runs import PredictedClip
from voice_emotion.waveforms import open_store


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
