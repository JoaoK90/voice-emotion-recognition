from collections import Counter
from pathlib import Path, PurePosixPath

import pytest

from voice_emotion.corpora import Corpus
from voice_emotion.data import ravdess
from voice_emotion.data.folds import assign_folds, split_clips
from voice_emotion.data.records import Clip, Gender, Speaker
from voice_emotion.emotions import Emotion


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


def _clip(speaker: str) -> Clip:
    return Clip(
        path=PurePosixPath(f"{speaker}.wav"),
        corpus=Corpus.RAVDESS,
        speaker=speaker,
        emotion=Emotion.ANGER,
    )


@pytest.mark.parametrize(("test_fold", "validation_fold"), [(0, 1), (3, 4), (4, 0)])
def test_split_tests_on_one_fold_and_validates_on_the_next(
    test_fold: int, validation_fold: int
) -> None:
    folds = {f"s{fold}": fold for fold in range(5)}
    clips = [_clip(speaker) for speaker in folds]

    split = split_clips(clips, folds, test_fold, n_folds=5)

    assert [clip.speaker for clip in split.test] == [f"s{test_fold}"]
    assert [clip.speaker for clip in split.validation] == [f"s{validation_fold}"]
    assert len(split.train) == 3


def test_split_never_puts_a_speaker_in_two_parts(speakers: list[Speaker]) -> None:
    folds = {fold.id: fold.fold for fold in assign_folds(speakers, n_folds=5, seed=0)}
    clips = [_clip(speaker.id) for speaker in speakers for _ in range(3)]

    for test_fold in range(5):
        parts = [
            {clip.speaker for clip in part} for part in split_clips(clips, folds, test_fold, 5)
        ]
        assert sum(len(part) for part in parts) == len(speakers)
        assert set.union(*parts) == {speaker.id for speaker in speakers}


@pytest.mark.parametrize("test_fold", [-1, 5])
def test_split_refuses_a_fold_that_does_not_exist(test_fold: int) -> None:
    with pytest.raises(ValueError, match=r"outside 0\.\.4"):
        split_clips([], {}, test_fold, n_folds=5)
