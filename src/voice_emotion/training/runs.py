"""What a training run leaves on disk, so every reported number can be traced back.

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

import numpy as np
import torch
import yaml
from pydantic import BaseModel, ConfigDict, NonNegativeInt
from torch import nn

from voice_emotion.config import Config, load_config
from voice_emotion.data.records import Clip, read_table, write_table
from voice_emotion.emotions import Emotion
from voice_emotion.evaluation import Scores
from voice_emotion.training.loop import EpochLog, Predictions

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
