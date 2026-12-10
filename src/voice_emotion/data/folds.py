"""Assign speakers to cross-validation folds."""

import itertools
import random
from collections import defaultdict
from collections.abc import Sequence

from voice_emotion.corpora import Corpus
from voice_emotion.data.records import FoldAssignment, Gender, Speaker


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
