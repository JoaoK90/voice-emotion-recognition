from pathlib import Path, PurePosixPath

import pytest

from tests.conftest import CREMA_D_DEMOGRAPHICS
from voice_emotion.corpora import Corpus
from voice_emotion.data import crema_d
from voice_emotion.data.records import Gender, Speaker
from voice_emotion.emotions import Emotion


@pytest.mark.parametrize(
    ("name", "speaker", "emotion"),
    [
        ("1001_DFA_ANG_XX.wav", "crema_d-1001", Emotion.ANGER),
        ("1047_IEO_FEA_HI.wav", "crema_d-1047", Emotion.FEAR),
        ("1091_WSI_SAD_LO.wav", "crema_d-1091", Emotion.SADNESS),
    ],
)
def test_parse_clip_reads_speaker_and_emotion(name: str, speaker: str, emotion: Emotion) -> None:
    path = PurePosixPath("raw/crema_d/AudioWAV") / name

    clip = crema_d.parse_clip(path)

    assert (clip.path, clip.corpus, clip.speaker, clip.emotion) == (
        path,
        Corpus.CREMA_D,
        speaker,
        emotion,
    )


def test_parse_clip_rejects_a_name_with_missing_codes() -> None:
    with pytest.raises(ValueError, match="not a CREMA-D file name"):
        crema_d.parse_clip(PurePosixPath("1001_DFA_ANG.wav"))


def test_parse_clip_rejects_an_unknown_emotion_code() -> None:
    with pytest.raises(KeyError, match="BOR"):
        crema_d.parse_clip(PurePosixPath("1001_DFA_BOR_XX.wav"))


def test_speakers_come_from_the_demographics_table(tmp_path: Path) -> None:
    (tmp_path / "VideoDemographics.csv").write_text(CREMA_D_DEMOGRAPHICS, encoding="utf-8")

    assert crema_d.speakers(tmp_path) == [
        Speaker(id="crema_d-1001", corpus=Corpus.CREMA_D, gender=Gender.MALE),
        Speaker(id="crema_d-1002", corpus=Corpus.CREMA_D, gender=Gender.FEMALE),
    ]


def test_download_fetches_metadata_then_every_listed_clip(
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
    monkeypatch.setattr(crema_d, "_FILES_URL", repository.as_uri())
    monkeypatch.setattr(crema_d, "_AUDIO_URL", repository.as_uri())
    corpus_dir = tmp_path / "crema_d"

    crema_d.download(corpus_dir)

    assert sorted(path.name for path in (corpus_dir / "AudioWAV").iterdir()) == [
        "1001_DFA_ANG_XX.wav",
        "1002_IEO_HAP_LO.wav",
    ]
    assert (corpus_dir / "VideoDemographics.csv").is_file()
