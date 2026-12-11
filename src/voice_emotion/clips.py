"""Speaker folds and the list of clips that every later stage reads.

The fold assignment and the split of one round are pure functions. Around them,
the data commands do the file work: download the corpora, write the folds file,
and list the clips of an experiment with :func:`list_clips`.
"""

import itertools
import logging
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from voice_emotion.config import Config, Corpus
from voice_emotion.corpora import (
    READERS,
    Clip,
    FoldAssignment,
    Gender,
    Speaker,
    read_table,
    write_table,
)

log = logging.getLogger(__name__)


class Split(NamedTuple):
    """The clips of one cross-validation round."""

    train: list[Clip]
    validation: list[Clip]
    test: list[Clip]


def assign_folds(speakers: Sequence[Speaker], n_folds: int, seed: int) -> list[FoldAssignment]:
    """Spread speakers over folds so each fold gets a similar mix of corpus and gender.

    Speakers are grouped by corpus and gender and shuffled inside each group.
    They are then dealt to the folds in turn, and the turn carries over from
    one group to the next. Fold sizes therefore differ by at most one, and so
    do the counts of each group per fold. Every speaker gets exactly one fold,
    which is what keeps a voice out of two splits.
    """
    ids = [speaker.id for speaker in speakers]
    if len(set(ids)) < len(ids):
        msg = "speaker ids must be unique"
        raise ValueError(msg)
    if len(speakers) < n_folds:
        msg = f"{len(speakers)} speakers cannot fill {n_folds} folds"
        raise ValueError(msg)

    groups: defaultdict[tuple[Corpus, Gender], list[Speaker]] = defaultdict(list)
    for speaker in sorted(speakers, key=lambda speaker: speaker.id):
        groups[speaker.corpus, speaker.gender].append(speaker)

    rng = random.Random(seed)
    turns = itertools.cycle(range(n_folds))
    dealt: list[FoldAssignment] = []
    for key in sorted(groups):
        group = groups[key]
        rng.shuffle(group)
        dealt += [
            FoldAssignment(
                id=speaker.id, corpus=speaker.corpus, gender=speaker.gender, fold=next(turns)
            )
            for speaker in group
        ]
    return sorted(dealt, key=lambda assignment: assignment.id)


def validation_fold(test_fold: int, n_folds: int) -> int:
    """The fold that picks the best epoch when ``test_fold`` is held out: the next one.

    It wraps around, so round 4 of 5 validates on fold 0.
    """
    if not 0 <= test_fold < n_folds:
        msg = f"test fold {test_fold} is outside 0..{n_folds - 1}"
        raise ValueError(msg)
    return (test_fold + 1) % n_folds


def split_clips(
    clips: Sequence[Clip], folds: Mapping[str, int], test_fold: int, n_folds: int
) -> Split:
    """Round ``test_fold``: test on that fold, validate on the next one, train on the rest.

    Each speaker has one fold, so no voice is ever in two parts of a split.
    """
    split = Split([], [], [])
    parts = {test_fold: split.test, validation_fold(test_fold, n_folds): split.validation}
    for clip in clips:
        parts.get(folds[clip.speaker], split.train).append(clip)
    return split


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
