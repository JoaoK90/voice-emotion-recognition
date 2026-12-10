import zipfile
from pathlib import Path, PurePosixPath

import pytest

from voice_emotion.corpora import Corpus
from voice_emotion.data import download, ravdess
from voice_emotion.data.records import Gender
from voice_emotion.emotions import Emotion


@pytest.mark.parametrize(
    ("name", "speaker", "emotion"),
    [
        ("03-01-01-01-01-01-01.wav", "ravdess-01", Emotion.NEUTRAL),
        ("03-01-05-02-02-02-12.wav", "ravdess-12", Emotion.ANGER),
        ("03-01-08-02-01-01-24.wav", "ravdess-24", Emotion.SURPRISE),
    ],
)
def test_parse_clip_reads_speaker_and_emotion(name: str, speaker: str, emotion: Emotion) -> None:
    path = PurePosixPath("raw/ravdess/Actor_01") / name

    clip = ravdess.parse_clip(path)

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
def test_parse_clip_rejects_other_files(name: str, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        ravdess.parse_clip(PurePosixPath(name))


def test_speakers_are_24_actors_with_gender_from_parity(tmp_path: Path) -> None:
    speakers = ravdess.speakers(tmp_path)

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
    monkeypatch.setattr(ravdess, "_ARCHIVE_URL", path.as_uri())
    monkeypatch.setattr(ravdess, "_ARCHIVE_MD5", download.md5(path))
    return path


def test_download_checks_and_unpacks_the_archive(archive: Path, tmp_path: Path) -> None:
    corpus_dir = tmp_path / "ravdess"

    ravdess.download(corpus_dir)

    assert (corpus_dir / "Actor_01" / "03-01-05-01-01-01-01.wav").is_file()


def test_download_rejects_a_corrupt_archive(
    archive: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ravdess, "_ARCHIVE_MD5", "0" * 32)

    with pytest.raises(ValueError, match="does not match the published MD5"):
        ravdess.download(tmp_path / "ravdess")


def test_download_skips_a_corpus_already_unpacked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus_dir = tmp_path / "ravdess"
    for actor in range(1, 25):
        (corpus_dir / f"Actor_{actor:02d}").mkdir(parents=True)
    monkeypatch.setattr(ravdess, "_ARCHIVE_URL", (tmp_path / "missing.zip").as_uri())

    ravdess.download(corpus_dir)

    assert not (corpus_dir / "Audio_Speech_Actors_01-24.zip").exists()
