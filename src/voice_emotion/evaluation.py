"""Scores, and what a training run leaves on disk, so every reported number can be traced back.

UAR (unweighted average recall, the mean of per-class recalls) is the main
number: neutral has half as many clips as the other emotions, and UAR gives
every class the same weight. Chance level is ``1 / classes`` whatever the
class balance.

A run folder ``runs/<time>-<model>-fold<k>/`` holds:

- ``config.yaml``: the whole config the run used;
- ``run.json``: model, folds, git commit, versions, clip counts, best epoch;
- ``history.csv``: losses and validation UAR of every epoch;
- ``metrics.json``: validation and test scores of the kept weights;
- ``predictions.csv`` and ``probabilities.npy``: the test clips, their true and
  predicted emotion, and the class probabilities in label order;
- ``weights.pt``: the model's state dict (the log-mel layer has no state).
"""

import json
import logging
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import yaml
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, NonNegativeFloat, NonNegativeInt, PositiveInt
from torch import nn

from voice_emotion.config import Config, Emotion, load_config
from voice_emotion.corpora import Clip, Record, read_table, write_table

Indices = NDArray[np.int64]


class Scores(BaseModel):
    """The summary metrics of one set of predictions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    uar: float
    accuracy: float
    macro_f1: float
    # Rows are true classes, columns predicted classes, in label order.
    confusion: list[list[int]]


def confusion_matrix(targets: Indices, predicted: Indices, n_classes: int) -> Indices:
    """Count of clips for every (true class, predicted class) pair."""
    if targets.shape != predicted.shape:
        msg = f"{len(targets)} targets but {len(predicted)} predictions"
        raise ValueError(msg)
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(matrix, (targets, predicted), 1)
    return matrix


def _per_class(numerator: Indices, denominator: Indices) -> NDArray[np.float64]:
    # A class with no clips contributes 0 instead of NaN.
    return np.divide(numerator, denominator, out=np.zeros(len(numerator)), where=denominator > 0)


def score(targets: Indices, predicted: Indices, n_classes: int) -> Scores:
    """UAR, accuracy, macro F1 and the confusion matrix of class predictions."""
    if len(targets) == 0:
        msg = "cannot score an empty set of predictions"
        raise ValueError(msg)
    matrix = confusion_matrix(targets, predicted, n_classes)
    hits = np.diag(matrix)
    true_counts, predicted_counts = matrix.sum(axis=1), matrix.sum(axis=0)
    recall = _per_class(hits, true_counts)
    # F1 = 2TP / (2TP + FP + FN), and 2TP + FP + FN is the sum of both counts.
    f1 = _per_class(2 * hits, true_counts + predicted_counts)
    return Scores(
        uar=float(recall.mean()),
        accuracy=float(hits.sum() / matrix.sum()),
        macro_f1=float(f1.mean()),
        confusion=matrix.tolist(),
    )


class EpochLog(Record):
    """One row of a run's training history."""

    epoch: PositiveInt
    train_loss: NonNegativeFloat
    validation_loss: NonNegativeFloat
    validation_uar: NonNegativeFloat
    learning_rate: NonNegativeFloat
    seconds: NonNegativeFloat


class Predictions(NamedTuple):
    """Class probabilities ``[clips, classes]`` and the true class of each clip."""

    probabilities: NDArray[np.float32]
    targets: Indices

    @property
    def predicted(self) -> Indices:
        """The most probable class of each clip."""
        return self.probabilities.argmax(axis=1)

    @property
    def loss(self) -> float:
        """Mean cross-entropy, with no class weights."""
        picked = self.probabilities[np.arange(len(self.targets)), self.targets]
        return float(-np.log(np.maximum(picked, np.finfo(np.float32).tiny)).mean())


log = logging.getLogger(__name__)

# The trained state dict, the only file a model bundle copies as it is.
WEIGHTS_FILE = "weights.pt"


class _Document(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class RunInfo(_Document):
    """Where a run's numbers come from."""

    model: str
    test_fold: NonNegativeInt
    validation_fold: NonNegativeInt
    git_commit: str
    # True when the working tree had uncommitted changes.
    git_dirty: bool
    torch_version: str
    device: str
    train_clips: NonNegativeInt
    validation_clips: NonNegativeInt
    test_clips: NonNegativeInt
    best_epoch: NonNegativeInt
    started: datetime
    finished: datetime


class RunMetrics(_Document):
    """Scores of the kept weights on the validation and test speakers."""

    labels: tuple[Emotion, ...]
    validation: Scores
    test: Scores


class PredictedClip(Clip):
    """A test clip with the emotion the model chose."""

    predicted: Emotion


def run_dir(runs_dir: Path, model: str, test_fold: int, started: datetime) -> Path:
    """New, empty folder for one run, named so that runs sort by time."""
    folder = runs_dir / f"{started:%Y%m%d-%H%M%S}-{model}-fold{test_fold}"
    folder.mkdir(parents=True)
    return folder


def git_state() -> tuple[str, bool]:
    """Commit of the working tree, and whether it has uncommitted changes.

    Raises when git or the repository is missing: a run that cannot say which
    code produced it is not worth keeping.
    """
    try:
        commit = _git("rev-parse", "HEAD")
        changes = _git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.CalledProcessError) as error:
        msg = "training records the git commit; run it from a clone of the repository"
        raise RuntimeError(msg) from error
    return commit, bool(changes)


def _git(*arguments: str) -> str:
    result = subprocess.run(["git", *arguments], capture_output=True, text=True, check=True)
    return result.stdout.strip()


def write_config(folder: Path, config: Config) -> None:
    """Save the config in the YAML format that ``load_config`` reads."""
    text = yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False)
    (folder / "config.yaml").write_text(text, encoding="utf-8")


def write_document(path: Path, document: BaseModel) -> None:
    """Save a record as indented JSON."""
    path.write_text(json.dumps(document.model_dump(mode="json"), indent=2), encoding="utf-8")


def write_results(
    folder: Path,
    info: RunInfo,
    history: list[EpochLog],
    metrics: RunMetrics,
    test: tuple[list[Clip], Predictions],
    model: nn.Module,
) -> None:
    """Write every file of a finished run except the config, saved at the start."""
    clips, predictions = test
    write_document(folder / "run.json", info)
    write_table(folder / "history.csv", EpochLog, history)
    write_document(folder / "metrics.json", metrics)
    write_table(
        folder / "predictions.csv",
        PredictedClip,
        (
            PredictedClip(**clip.model_dump(), predicted=metrics.labels[index])
            for clip, index in zip(clips, predictions.predicted, strict=True)
        ),
    )
    np.save(folder / "probabilities.npy", predictions.probabilities)
    torch.save(model.state_dict(), folder / WEIGHTS_FILE)


@dataclass(frozen=True)
class FinishedRun:
    """What a finished run folder holds, apart from the weights."""

    folder: Path
    config: Config
    info: RunInfo
    metrics: RunMetrics
    predictions: list[PredictedClip]


def read_run(folder: Path) -> FinishedRun:
    """Read a run folder written by :func:`write_config` and :func:`write_results`."""
    return FinishedRun(
        folder=folder,
        config=load_config(folder / "config.yaml"),
        info=RunInfo.model_validate_json((folder / "run.json").read_text(encoding="utf-8")),
        metrics=RunMetrics.model_validate_json(
            (folder / "metrics.json").read_text(encoding="utf-8")
        ),
        predictions=read_table(folder / "predictions.csv", PredictedClip),
    )


def collect_runs(runs_dir: Path) -> dict[str, list[FinishedRun]]:
    """The clean finished runs under ``runs_dir``, by model, each list sorted by test fold.

    A folder without ``metrics.json`` belongs to a run that crashed, and a run
    made with uncommitted changes has no commit that describes its code: both
    are left out. Two clean runs of the same model and test fold are an error,
    since a report would have to pick one of them.
    """
    by_model: dict[str, list[FinishedRun]] = defaultdict(list)
    for folder in sorted(path for path in runs_dir.iterdir() if path.is_dir()):
        if not (folder / "metrics.json").exists():
            log.info("Skipping %s: the run did not finish", folder.name)
            continue
        run = read_run(folder)
        if run.info.git_dirty:
            log.info("Skipping %s: it ran with uncommitted changes", folder.name)
            continue
        by_model[run.info.model].append(run)
    for model, model_runs in by_model.items():
        folds = [run.info.test_fold for run in model_runs]
        repeated = sorted({fold for fold in folds if folds.count(fold) > 1})
        if repeated:
            msg = f"{model} has more than one clean run for test folds {repeated}; keep one each"
            raise ValueError(msg)
        model_runs.sort(key=lambda run: run.info.test_fold)
    if not by_model:
        msg = f"no finished clean run in {runs_dir}"
        raise ValueError(msg)
    return dict(by_model)


def now() -> datetime:
    """Current time in UTC, so runs from different machines compare."""
    return datetime.now(UTC)
