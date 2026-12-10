from collections.abc import Iterator
from pathlib import Path, PurePosixPath

import pytest
from pydantic import ValidationError

from voice_emotion.corpora import Corpus
from voice_emotion.data.records import (
    Clip,
    FoldAssignment,
    Gender,
    read_table,
    write_table,
)
from voice_emotion.emotions import Emotion

CLIPS = [
    Clip(
        path=PurePosixPath("raw/ravdess/Actor_01/03-01-05-01-01-01-01.wav"),
        corpus=Corpus.RAVDESS,
        speaker="ravdess-01",
        emotion=Emotion.ANGER,
    ),
    Clip(
        path=PurePosixPath("raw/crema_d/AudioWAV/1001_DFA_SAD_XX.wav"),
        corpus=Corpus.CREMA_D,
        speaker="crema_d-1001",
        emotion=Emotion.SADNESS,
    ),
]


def test_tables_round_trip(tmp_path: Path) -> None:
    folds = [FoldAssignment(id="ravdess-01", corpus=Corpus.RAVDESS, gender=Gender.MALE, fold=3)]

    write_table(tmp_path / "clips.csv", Clip, CLIPS)
    write_table(tmp_path / "folds.csv", FoldAssignment, folds)

    assert read_table(tmp_path / "clips.csv", Clip) == CLIPS
    assert read_table(tmp_path / "folds.csv", FoldAssignment) == folds


def test_table_has_one_column_per_field_forward_slashes_and_lf_endings(tmp_path: Path) -> None:
    path = tmp_path / "clips.csv"
    write_table(path, Clip, CLIPS[:1])

    assert path.read_bytes().decode("utf-8") == (
        "path,corpus,speaker,emotion\n"
        "raw/ravdess/Actor_01/03-01-05-01-01-01-01.wav,ravdess,ravdess-01,anger\n"
    )


@pytest.mark.parametrize(
    ("content", "error"),
    [
        pytest.param(
            "path,corpus,speaker,emotion,extra\na.wav,ravdess,s,anger,1\n",
            "Extra inputs",
            id="unknown column",
        ),
        pytest.param(
            "path,corpus,speaker,emotion\na.wav,ravdess,s,joy\n",
            "Input should be",
            id="unknown emotion",
        ),
        pytest.param(
            "path,corpus,speaker\na.wav,ravdess,s\n", "Field required", id="missing column"
        ),
    ],
)
def test_read_table_rejects_invalid_rows(tmp_path: Path, content: str, error: str) -> None:
    path = tmp_path / "clips.csv"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValidationError, match=error):
        read_table(path, Clip)


def test_failed_write_keeps_the_previous_table(tmp_path: Path) -> None:
    path = tmp_path / "clips.csv"
    write_table(path, Clip, CLIPS)
    before = path.read_bytes()

    def broken() -> Iterator[Clip]:
        yield CLIPS[0]
        raise RuntimeError("disk full")

    with pytest.raises(RuntimeError, match="disk full"):
        write_table(path, Clip, broken())

    assert path.read_bytes() == before
    assert [file.name for file in tmp_path.iterdir()] == ["clips.csv"]
