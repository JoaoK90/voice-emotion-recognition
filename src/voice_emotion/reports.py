"""The cross-validation report: every number and figure the README quotes.

``voice-emotion report`` reads the clean finished runs under
``training.runs_dir`` (see :func:`~voice_emotion.training.runs.collect_runs`)
and writes ``results.md``, ``results.json`` and one confusion matrix per model.
"""

import logging
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Self

import numpy as np
from matplotlib.figure import Figure
from pydantic import BaseModel, ConfigDict

from voice_emotion.corpora import Corpus
from voice_emotion.emotions import Emotion
from voice_emotion.evaluation import Indices, score
from voice_emotion.training.runs import FinishedRun, PredictedClip, collect_runs

log = logging.getLogger(__name__)

_CORPUS_NAMES = {Corpus.RAVDESS: "RAVDESS", Corpus.CREMA_D: "CREMA-D"}
# Confusion cells darker than this many percent get white text.
_DARK_CELL_PERCENT = 50


class _Document(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Spread(_Document):
    """A score over the test folds: mean and sample standard deviation."""

    mean: float
    # None when there is a single fold, which has no spread to measure.
    std: float | None

    @classmethod
    def of(cls, values: Sequence[float]) -> Self:
        """Summarise one value per fold."""
        std = statistics.stdev(values) if len(values) > 1 else None
        return cls(mean=statistics.fmean(values), std=std)

    def __str__(self) -> str:
        return f"{self.mean:.3f}" if self.std is None else f"{self.mean:.3f} ± {self.std:.3f}"


class RunRow(_Document):
    """One line of the table of runs."""

    model: str
    test_fold: int
    test_uar: float
    validation_uar: float
    best_epoch: int
    commit: str
    device: str
    folder: str


class ModelSummary(_Document):
    """Test scores of one model over its folds."""

    model: str
    folds: list[int]
    uar: Spread
    accuracy: Spread
    macro_f1: Spread
    uar_by_corpus: dict[Corpus, Spread]
    # From the confusion matrix summed over the folds.
    recall_by_emotion: dict[Emotion, float]
    # Rows are true classes, columns predicted ones, summed over the folds.
    confusion: list[list[int]]


class Report(_Document):
    """Everything ``results.md`` shows, also saved as ``results.json``."""

    labels: tuple[Emotion, ...]
    chance_uar: float
    models: list[ModelSummary]
    runs: list[RunRow]


def _indices(clips: Sequence[PredictedClip], labels: Sequence[Emotion]) -> tuple[Indices, Indices]:
    targets = np.array([labels.index(clip.emotion) for clip in clips], dtype=np.int64)
    predicted = np.array([labels.index(clip.predicted) for clip in clips], dtype=np.int64)
    return targets, predicted


def _corpus_uar(run: FinishedRun, corpus: Corpus) -> float | None:
    labels = run.metrics.labels
    clips = [clip for clip in run.predictions if clip.corpus is corpus]
    return score(*_indices(clips, labels), len(labels)).uar if clips else None


def summarise(runs: Sequence[FinishedRun]) -> ModelSummary:
    """Mean and spread of one model's test scores, per corpus and per emotion too."""
    labels = runs[0].metrics.labels
    tests = [run.metrics.test for run in runs]
    confusion = np.sum([test.confusion for test in tests], axis=0)
    recall = np.diag(confusion) / confusion.sum(axis=1)
    by_corpus = {
        corpus: [uar for run in runs if (uar := _corpus_uar(run, corpus)) is not None]
        for corpus in Corpus
    }
    return ModelSummary(
        model=runs[0].info.model,
        folds=[run.info.test_fold for run in runs],
        uar=Spread.of([test.uar for test in tests]),
        accuracy=Spread.of([test.accuracy for test in tests]),
        macro_f1=Spread.of([test.macro_f1 for test in tests]),
        uar_by_corpus={corpus: Spread.of(uars) for corpus, uars in by_corpus.items() if uars},
        recall_by_emotion=dict(zip(labels, recall.tolist(), strict=True)),
        confusion=confusion.tolist(),
    )


def build_report(runs_dir: Path) -> Report:
    """Summarise every model that has clean finished runs, best mean UAR first."""
    by_model = collect_runs(runs_dir)
    every_run = [run for runs in by_model.values() for run in runs]
    labels = every_run[0].metrics.labels
    if any(run.metrics.labels != labels for run in every_run):
        msg = "the runs do not share the same labels, so their scores cannot be compared"
        raise ValueError(msg)
    summaries = sorted(
        (summarise(runs) for runs in by_model.values()), key=lambda s: s.uar.mean, reverse=True
    )
    rows = [
        RunRow(
            model=run.info.model,
            test_fold=run.info.test_fold,
            test_uar=run.metrics.test.uar,
            validation_uar=run.metrics.validation.uar,
            best_epoch=run.info.best_epoch,
            commit=run.info.git_commit[:7],
            device=run.info.device,
            folder=run.folder.name,
        )
        for summary in summaries
        for run in by_model[summary.model]
    ]
    return Report(labels=labels, chance_uar=1 / len(labels), models=summaries, runs=rows)


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]


def render_markdown(report: Report) -> str:
    """The report as Markdown, ready to paste into the README."""
    corpora = [corpus for corpus in Corpus if any(corpus in m.uar_by_corpus for m in report.models)]
    lines = [
        "# Cross-validation results",
        "",
        "Written by `voice-emotion report` from the run folders; do not edit by hand.",
        "",
        "Each model was trained once per fold of `splits/speaker_folds.csv`. It was tested on "
        "that fold and kept the epoch with the best UAR on the next one, so the test speakers "
        "were never heard in training. Scores are the mean ± sample standard deviation over "
        f"the folds. With {len(report.labels)} classes, chance UAR is {report.chance_uar:.3f}.",
        "",
        "## Test scores",
        "",
        *_table(
            ["Model", "Folds", "UAR", "Accuracy", "Macro F1"],
            [[m.model, len(m.folds), m.uar, m.accuracy, m.macro_f1] for m in report.models],
        ),
        "",
        "## UAR by corpus",
        "",
        *_table(
            ["Model", *(_CORPUS_NAMES[corpus] for corpus in corpora)],
            [[m.model, *(m.uar_by_corpus.get(c, "n/a") for c in corpora)] for m in report.models],
        ),
        "",
        "## Recall by emotion",
        "",
        "From the confusion matrix summed over the test folds.",
        "",
        *_table(
            ["Model", *report.labels],
            [
                [m.model, *(f"{m.recall_by_emotion[label]:.3f}" for label in report.labels)]
                for m in report.models
            ],
        ),
        "",
        "## Runs",
        "",
        *_table(
            ["Model", "Test fold", "Test UAR", "Validation UAR", "Best epoch", "Commit", "Device"],
            [
                [
                    r.model,
                    r.test_fold,
                    f"{r.test_uar:.3f}",
                    f"{r.validation_uar:.3f}",
                    r.best_epoch,
                    f"`{r.commit}`",
                    r.device,
                ]
                for r in report.runs
            ],
        ),
        "",
    ]
    return "\n".join(lines)


def confusion_figure(summary: ModelSummary, labels: Sequence[Emotion]) -> Figure:
    """Confusion matrix summed over the folds, each row in percent of its true class."""
    counts = np.array(summary.confusion, dtype=np.float64)
    percent = 100 * counts / counts.sum(axis=1, keepdims=True)
    figure = Figure(figsize=(5.5, 4.8), layout="constrained")
    axes = figure.add_subplot()
    image = axes.imshow(percent, cmap="Purples", vmin=0, vmax=100)
    for (row, column), value in np.ndenumerate(percent):
        color = "white" if value > _DARK_CELL_PERCENT else "black"
        axes.text(column, row, f"{value:.0f}", ha="center", va="center", color=color)
    ticks = range(len(labels))
    axes.set_xticks(ticks, [str(label) for label in labels], rotation=45, ha="right")
    axes.set_yticks(ticks, [str(label) for label in labels])
    axes.set_xlabel("Predicted emotion")
    axes.set_ylabel("True emotion")
    axes.set_title(f"{summary.model}: {len(summary.folds)} test folds, % of each row")
    figure.colorbar(image, ax=axes, label="% of the true class")
    return figure


def write_report(report: Report, out_dir: Path) -> None:
    """Write ``results.md``, ``results.json`` and ``confusion-<model>.png`` into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.md").write_text(render_markdown(report), encoding="utf-8")
    (out_dir / "results.json").write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    for summary in report.models:
        figure = confusion_figure(summary, report.labels)
        figure.savefig(out_dir / f"confusion-{summary.model}.png", dpi=150)
    log.info("Wrote the report of %d models to %s", len(report.models), out_dir)
