"""Data commands: download the corpora, assign speaker folds, list the clips.

These functions do the file work around the pure parts (the corpus readers
and the fold assignment). The command line calls them with a loaded config,
and later stages call :func:`list_clips` to get the clips of an experiment.
"""

import logging
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Protocol

from voice_emotion.config import Config
from voice_emotion.corpora import Corpus
from voice_emotion.data import crema_d, ravdess
from voice_emotion.data.folds import assign_folds
from voice_emotion.data.records import Clip, FoldAssignment, Speaker, read_table, write_table

log = logging.getLogger(__name__)


class CorpusReader(Protocol):
    """Functions that each corpus module defines."""

    def download(self, corpus_dir: Path) -> None:
        """Put the corpus files in ``corpus_dir``, skipping what is already there."""

    def speakers(self, corpus_dir: Path) -> list[Speaker]:
        """List every speaker of the corpus with their gender."""

    def parse_clip(self, path: PurePosixPath) -> Clip:
        """Read the labels of one audio file from its name."""


READERS: dict[Corpus, CorpusReader] = {Corpus.CREMA_D: crema_d, Corpus.RAVDESS: ravdess}


def corpus_dir(config: Config, corpus: Corpus) -> Path:
    """Folder that holds the downloaded files of one corpus."""
    return config.data.root / "raw" / corpus


def make_folds(config: Config) -> None:
    """Assign every speaker of the configured corpora to a fold and write the folds file.

    Run it once and commit the file. Training reads the folds from it, so the
    split stays the same on every machine.
    """
    speakers = [
        speaker
        for corpus in config.data.corpora
        for speaker in READERS[corpus].speakers(corpus_dir(config, corpus))
    ]
    folds = assign_folds(speakers, config.data.n_folds, config.data.seed)
    write_table(config.data.folds_file, FoldAssignment, folds)
    log.info(
        "Wrote %d speakers in %d folds to %s",
        len(folds),
        config.data.n_folds,
        config.data.folds_file,
    )


def prepare_data(config: Config) -> None:
    """Download the configured corpora, then check that every clip can be used."""
    for corpus in config.data.corpora:
        log.info("Downloading %s (files already on disk are kept)", corpus)
        READERS[corpus].download(corpus_dir(config, corpus))
    clips = list_clips(config)
    log.info("Found %d clips with a configured emotion", len(clips))
    for (corpus, emotion), count in sorted(Counter((c.corpus, c.emotion) for c in clips).items()):
        log.info("  %-8s %-10s %5d", corpus, emotion, count)


def speaker_folds(config: Config) -> dict[str, int]:
    """Fold of every speaker, read from the committed folds file."""
    return {row.id: row.fold for row in read_table(config.data.folds_file, FoldAssignment)}


def list_clips(config: Config) -> list[Clip]:
    """List the downloaded clips whose emotion is one of the configured labels.

    The list comes from the files on disk, sorted by path, so it cannot go
    stale. Raises if a clip's speaker has no fold, since training could not
    place that clip.
    """
    folds = speaker_folds(config)
    clips = [
        clip
        for corpus in config.data.corpora
        for clip in _scan(config, corpus)
        if clip.emotion in config.labels
    ]
    missing = sorted({clip.speaker for clip in clips} - folds.keys())
    if missing:
        msg = f"{config.data.folds_file} has no fold for {', '.join(missing)}"
        raise ValueError(msg)
    return clips


def _scan(config: Config, corpus: Corpus) -> list[Clip]:
    folder = corpus_dir(config, corpus)
    files = sorted(folder.rglob("*.wav"))
    if not files:
        msg = f"no {corpus} audio in {folder}"
        raise FileNotFoundError(msg)
    return [
        _parse(corpus, PurePosixPath(file.relative_to(config.data.root).as_posix()))
        for file in files
    ]


def _parse(corpus: Corpus, path: PurePosixPath) -> Clip:
    try:
        return READERS[corpus].parse_clip(path)
    except (KeyError, ValueError) as error:
        msg = f"cannot read the labels of {path}"
        raise ValueError(msg) from error
