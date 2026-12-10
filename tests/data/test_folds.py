from collections import Counter
from pathlib import Path

import pytest

from voice_emotion.corpora import Corpus
from voice_emotion.data import ravdess
from voice_emotion.data.folds import assign_folds
from voice_emotion.data.records import Gender, Speaker


@pytest.fixture
def speakers(tmp_path: Path) -> list[Speaker]:
    """The real speaker mix: 24 RAVDESS actors and 91 CREMA-D actors (48 men, 43 women)."""
    crema_d = [
        Speaker(
            id=f"crema_d-{1001 + index}",
            corpus=Corpus.CREMA_D,
            gender=Gender.MALE if index < 48 else Gender.FEMALE,
        )
        for index in range(91)
    ]
    return ravdess.speakers(tmp_path) + crema_d


def test_every_speaker_gets_exactly_one_fold(speakers: list[Speaker]) -> None:
    folds = assign_folds(speakers, n_folds=5, seed=0)

    assert [fold.id for fold in folds] == sorted(speaker.id for speaker in speakers)
    assert {fold.fold for fold in folds} == set(range(5))


def test_fold_sizes_differ_by_at_most_one(speakers: list[Speaker]) -> None:
    sizes = Counter(fold.fold for fold in assign_folds(speakers, n_folds=5, seed=0))

    assert max(sizes.values()) - min(sizes.values()) <= 1


def test_each_corpus_and_gender_is_spread_evenly(speakers: list[Speaker]) -> None:
    folds = assign_folds(speakers, n_folds=5, seed=0)

    for corpus in Corpus:
        for gender in Gender:
            per_fold = Counter(
                fold.fold for fold in folds if (fold.corpus, fold.gender) == (corpus, gender)
            )
            counts = [per_fold[index] for index in range(5)]
            assert max(counts) - min(counts) <= 1, (corpus, gender, counts)


def test_the_seed_alone_decides_the_assignment(speakers: list[Speaker]) -> None:
    first = assign_folds(speakers, n_folds=5, seed=7)

    assert assign_folds(list(reversed(speakers)), n_folds=5, seed=7) == first
    assert assign_folds(speakers, n_folds=5, seed=8) != first


def test_repeated_speaker_ids_are_rejected(speakers: list[Speaker]) -> None:
    with pytest.raises(ValueError, match="must be unique"):
        assign_folds([*speakers, speakers[0]], n_folds=5, seed=0)


def test_too_few_speakers_are_rejected(speakers: list[Speaker]) -> None:
    with pytest.raises(ValueError, match="cannot fill 5 folds"):
        assign_folds(speakers[:4], n_folds=5, seed=0)
