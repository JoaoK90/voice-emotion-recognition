"""Assign speakers to cross-validation folds."""

import itertools
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import NamedTuple

from voice_emotion.corpora import Corpus
from voice_emotion.data.records import Clip, FoldAssignment, Gender, Speaker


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
