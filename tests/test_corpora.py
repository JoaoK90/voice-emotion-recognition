import zipfile
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from urllib.error import URLError

import pytest
from pydantic import ValidationError

from tests.conftest import CREMA_D_DEMOGRAPHICS
from voice_emotion import corpora
from voice_emotion.config import Corpus, Emotion
from voice_emotion.corpora import (
    Clip,
    FoldAssignment,
    Gender,
    Speaker,
    read_table,
    write_table,
)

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


@pytest.fixture(autouse=True)
def no_retry_delay(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    delays: list[float] = []
    monkeypatch.setattr("time.sleep", delays.append)
    return delays


def test_fetch_copies_the_file(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"audio")
    destination = tmp_path / "out" / "copy.bin"

    corpora.fetch(source.as_uri(), destination)

    assert destination.read_bytes() == b"audio"


def test_fetch_keeps_a_file_that_is_already_there(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"new")
    destination = tmp_path / "copy.bin"
    destination.write_bytes(b"old")

    corpora.fetch(source.as_uri(), destination)

    assert destination.read_bytes() == b"old"


def test_fetch_retries_then_raises_and_leaves_nothing_behind(
    tmp_path: Path, no_retry_delay: list[float]
) -> None:
    destination = tmp_path / "copy.bin"

    with pytest.raises(URLError):
        corpora.fetch((tmp_path / "missing.bin").as_uri(), destination)

    assert len(no_retry_delay) == 2  # three attempts, two waits
    assert list(tmp_path.iterdir()) == []


def test_fetch_all_downloads_every_pair(tmp_path: Path) -> None:
    sources = []
    for index in range(5):
        source = tmp_path / f"{index}.bin"
        source.write_bytes(bytes([index]))
        sources.append(source)

    corpora.fetch_all(
        ((source.as_uri(), tmp_path / "out" / source.name) for source in sources), workers=3
    )

    assert sorted(path.read_bytes() for path in (tmp_path / "out").iterdir()) == [
        bytes([index]) for index in range(5)
    ]


def test_fetch_all_raises_the_first_failure(tmp_path: Path) -> None:
    with pytest.raises(URLError):
        corpora.fetch_all([((tmp_path / "missing.bin").as_uri(), tmp_path / "x.bin")], workers=2)


def test_md5_matches_the_reference_digest(tmp_path: Path) -> None:
    path = tmp_path / "abc.txt"
    path.write_bytes(b"abc")

    assert corpora.md5(path) == "900150983cd24fb0d6963f7d28e17f72"


@pytest.mark.parametrize(
    ("name", "speaker", "emotion"),
    [
        ("03-01-01-01-01-01-01.wav", "ravdess-01", Emotion.NEUTRAL),
        ("03-01-05-02-02-02-12.wav", "ravdess-12", Emotion.ANGER),
        ("03-01-08-02-01-01-24.wav", "ravdess-24", Emotion.SURPRISE),
    ],
)
def test_ravdess_parse_clip_reads_labels(name: str, speaker: str, emotion: Emotion) -> None:
    path = PurePosixPath("raw/ravdess/Actor_01") / name

    clip = corpora.Ravdess().parse_clip(path)

    assert (clip.path, clip.corpus, clip.speaker, clip.emotion) == (
        path,
        Corpus.RAVDESS,
        speaker,
        emotion,
    )


@pytest.mark.parametrize(
    ("name", "error"),
    [
        pytest.param("01-01-05-01-01-01-01.wav", "not an audio-only speech clip", id="video"),
        pytest.param("03-02-05-01-01-01-01.wav", "not an audio-only speech clip", id="song"),
        pytest.param("03-01-05-01-01-01.wav", "not a RAVDESS file name", id="six codes"),
    ],
)
def test_ravdess_parse_clip_rejects_other_files(name: str, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        corpora.Ravdess().parse_clip(PurePosixPath(name))


def test_ravdess_speakers_are_24_actors_with_gender_from_parity(tmp_path: Path) -> None:
    speakers = corpora.Ravdess().speakers(tmp_path)

    assert [speaker.id for speaker in speakers[:2]] == ["ravdess-01", "ravdess-02"]
    assert [speaker.gender for speaker in speakers[:2]] == [Gender.MALE, Gender.FEMALE]
    assert len(speakers) == 24
    assert sum(speaker.gender is Gender.MALE for speaker in speakers) == 12


@pytest.fixture
def archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A tiny stand-in for the Zenodo archive, served from a file URL."""
    path = tmp_path / "archive.zip"
    with zipfile.ZipFile(path, "w") as contents:
        contents.writestr("Actor_01/03-01-05-01-01-01-01.wav", b"")
    monkeypatch.setattr(corpora, "_RAVDESS_ARCHIVE_URL", path.as_uri())
    monkeypatch.setattr(corpora, "_RAVDESS_ARCHIVE_MD5", corpora.md5(path))
    return path


def test_ravdess_download_checks_and_unpacks_the_archive(archive: Path, tmp_path: Path) -> None:
    corpus_dir = tmp_path / "ravdess"

    corpora.Ravdess().download(corpus_dir)

    assert (corpus_dir / "Actor_01" / "03-01-05-01-01-01-01.wav").is_file()


def test_ravdess_download_rejects_a_corrupt_archive(
    archive: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(corpora, "_RAVDESS_ARCHIVE_MD5", "0" * 32)

    with pytest.raises(ValueError, match="does not match the published MD5"):
        corpora.Ravdess().download(tmp_path / "ravdess")


def test_ravdess_download_skips_a_corpus_already_unpacked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus_dir = tmp_path / "ravdess"
    for actor in range(1, 25):
        (corpus_dir / f"Actor_{actor:02d}").mkdir(parents=True)
    monkeypatch.setattr(corpora, "_RAVDESS_ARCHIVE_URL", (tmp_path / "missing.zip").as_uri())

    corpora.Ravdess().download(corpus_dir)

    assert not (corpus_dir / "Audio_Speech_Actors_01-24.zip").exists()


@pytest.mark.parametrize(
    ("name", "speaker", "emotion"),
    [
        ("1001_DFA_ANG_XX.wav", "crema_d-1001", Emotion.ANGER),
        ("1047_IEO_FEA_HI.wav", "crema_d-1047", Emotion.FEAR),
        ("1091_WSI_SAD_LO.wav", "crema_d-1091", Emotion.SADNESS),
    ],
)
def test_crema_d_parse_clip_reads_labels(name: str, speaker: str, emotion: Emotion) -> None:
    path = PurePosixPath("raw/crema_d/AudioWAV") / name

    clip = corpora.CremaD().parse_clip(path)

    assert (clip.path, clip.corpus, clip.speaker, clip.emotion) == (
        path,
        Corpus.CREMA_D,
        speaker,
        emotion,
    )


def test_crema_d_parse_clip_rejects_a_name_with_missing_codes() -> None:
    with pytest.raises(ValueError, match="not a CREMA-D file name"):
        corpora.CremaD().parse_clip(PurePosixPath("1001_DFA_ANG.wav"))


def test_crema_d_parse_clip_rejects_an_unknown_emotion_code() -> None:
    with pytest.raises(KeyError, match="BOR"):
        corpora.CremaD().parse_clip(PurePosixPath("1001_DFA_BOR_XX.wav"))


def test_crema_d_speakers_come_from_the_demographics_table(tmp_path: Path) -> None:
    (tmp_path / "VideoDemographics.csv").write_text(CREMA_D_DEMOGRAPHICS, encoding="utf-8")

    assert corpora.CremaD().speakers(tmp_path) == [
        Speaker(id="crema_d-1001", corpus=Corpus.CREMA_D, gender=Gender.MALE),
        Speaker(id="crema_d-1002", corpus=Corpus.CREMA_D, gender=Gender.FEMALE),
    ]


def test_crema_d_download_fetches_metadata_then_every_listed_clip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = tmp_path / "repository"
    (repository / "processedResults").mkdir(parents=True)
    (repository / "AudioWAV").mkdir()
    (repository / "VideoDemographics.csv").write_text(CREMA_D_DEMOGRAPHICS, encoding="utf-8")
    (repository / "processedResults" / "summaryTable.csv").write_text(
        '"","FileName","VoiceVote"\n"1","1001_DFA_ANG_XX","A"\n"2","1002_IEO_HAP_LO","H"\n',
        encoding="utf-8",
    )
    for name in ("1001_DFA_ANG_XX.wav", "1002_IEO_HAP_LO.wav"):
        (repository / "AudioWAV" / name).write_bytes(b"RIFF")
    monkeypatch.setattr(corpora, "_CREMA_D_FILES_URL", repository.as_uri())
    monkeypatch.setattr(corpora, "_CREMA_D_AUDIO_URL", repository.as_uri())
    corpus_dir = tmp_path / "crema_d"

    corpora.CremaD().download(corpus_dir)

    assert sorted(path.name for path in (corpus_dir / "AudioWAV").iterdir()) == [
        "1001_DFA_ANG_XX.wav",
        "1002_IEO_HAP_LO.wav",
    ]
    assert (corpus_dir / "VideoDemographics.csv").is_file()
