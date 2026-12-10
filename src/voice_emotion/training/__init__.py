"""``voice-emotion train``: train one model on one or more rounds of the speaker folds.

For round ``k`` the model trains on three folds, picks its best epoch on fold
``k + 1`` and is scored once on fold ``k``, whose speakers it never heard.
"""

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

from voice_emotion.config import Config, TrainingConfig
from voice_emotion.data.folds import Split, split_clips, validation_fold
from voice_emotion.data.prepare import list_clips, speaker_folds
from voice_emotion.data.records import Clip
from voice_emotion.evaluation import Scores, score
from voice_emotion.models import EmotionNet, build_model, model_config
from voice_emotion.training import runs
from voice_emotion.training.dataset import ClipDataset, loader
from voice_emotion.training.loop import (
    EpochLog,
    Predictions,
    best_epoch,
    class_weights,
    fit,
    predict,
)
from voice_emotion.waveforms import WaveformStore, open_store_for

log = logging.getLogger(__name__)


def resolve_device(training: TrainingConfig) -> torch.device:
    """The configured device, or an error when it is a GPU that PyTorch cannot see."""
    if training.device == "cuda" and not torch.cuda.is_available():
        msg = (
            "training.device is cuda but PyTorch sees no GPU; install the GPU build "
            "with `uv sync --extra cu130` or set training.device to cpu"
        )
        raise RuntimeError(msg)
    return torch.device(training.device)


@dataclass(frozen=True)
class _Round:
    """One model trained on one round of the folds."""

    config: Config
    model: str
    test_fold: int
    device: torch.device

    @property
    def validation_fold(self) -> int:
        return validation_fold(self.test_fold, self.config.data.n_folds)


def train(config: Config, model: str, test_folds: Iterable[int]) -> list[Path]:
    """Train ``model`` once per test fold and return the run folders."""
    model_config(config, model)  # an unknown name fails before any data is read
    device = resolve_device(config.training)
    clips = list_clips(config)
    store = open_store_for(config, clips)
    folds = speaker_folds(config)
    return [
        _train_round(_Round(config, model, test_fold, device), clips, folds, store)
        for test_fold in test_folds
    ]


def _train_round(
    round_: _Round, clips: list[Clip], folds: Mapping[str, int], store: WaveformStore
) -> Path:
    config = round_.config
    started = runs.now()
    folder = runs.run_dir(config.training.runs_dir, round_.model, round_.test_fold, started)
    runs.write_config(folder, config)
    commit, dirty = runs.git_state()
    log.info("Training %s with test fold %d in %s", round_.model, round_.test_fold, folder)

    torch.manual_seed(config.training.seed)
    split = split_clips(clips, folds, round_.test_fold, config.data.n_folds)
    train_set, validation_set, test_set = _datasets(config, store, split)
    model = build_model(config, round_.model).to(round_.device)
    history = _fit(round_, model, train_set, validation_set)
    validation, test = (_predict(round_, model, part) for part in (validation_set, test_set))
    metrics = runs.RunMetrics(
        labels=config.labels, validation=_score(round_, validation), test=_score(round_, test)
    )
    info = runs.RunInfo(
        model=round_.model,
        test_fold=round_.test_fold,
        validation_fold=round_.validation_fold,
        git_commit=commit,
        git_dirty=dirty,
        torch_version=torch.__version__,
        device=_device_name(round_.device),
        train_clips=len(split.train),
        validation_clips=len(split.validation),
        test_clips=len(split.test),
        best_epoch=best_epoch(history).epoch,
        started=started,
        finished=runs.now(),
    )
    runs.write_results(folder, info, history, metrics, (split.test, test), model)
    log.info("Test UAR %.3f, accuracy %.3f", metrics.test.uar, metrics.test.accuracy)
    return folder


def _datasets(
    config: Config, store: WaveformStore, split: Split
) -> tuple[ClipDataset, ClipDataset, ClipDataset]:
    """Training clips get random time shifts; validation and test clips are centred."""

    def dataset(clips: list[Clip], *, random_shift: bool) -> ClipDataset:
        length = config.features.clip_samples
        return ClipDataset(store, clips, config.labels, length, random_shift=random_shift)

    return (
        dataset(split.train, random_shift=True),
        dataset(split.validation, random_shift=False),
        dataset(split.test, random_shift=False),
    )


def _fit(
    round_: _Round, model: EmotionNet, train_set: ClipDataset, validation_set: ClipDataset
) -> list[EpochLog]:
    training = round_.config.training
    n_classes = len(round_.config.labels)
    weights = (
        class_weights(train_set.targets, n_classes)
        if training.balance_classes
        else torch.ones(n_classes)
    )
    return fit(
        model,
        loader(train_set, training.batch_size, shuffle=True),
        loader(validation_set, training.batch_size, shuffle=False),
        model_config(round_.config, round_.model).learning_rate,
        weights,
        training,
    )


def _predict(round_: _Round, model: EmotionNet, dataset: ClipDataset) -> Predictions:
    training = round_.config.training
    batches = loader(dataset, training.batch_size, shuffle=False)
    return predict(model, batches, round_.device, training)


def _score(round_: _Round, predictions: Predictions) -> Scores:
    return score(predictions.targets, predictions.predicted, len(round_.config.labels))


def _device_name(device: torch.device) -> str:
    return torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"


__all__ = ["resolve_device", "train"]
