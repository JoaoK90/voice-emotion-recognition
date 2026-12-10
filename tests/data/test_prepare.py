import logging
from pathlib import Path, PurePosixPath

import pytest

from voice_emotion.config import Config
from voice_emotion.data import crema_d, prepare, ravdess
from voice_emotion.data.records import FoldAssignment, read_table, write_table
from voice_emotion.emotions import Emotion


def test_make_folds_covers_the_speakers_of_every_corpus(fake_corpora: Config) -> None:
    prepare.make_folds(fake_corpora)

    folds = read_table(fake_corpora.data.folds_file, FoldAssignment)
    assert len(folds) == 24 + 2
    assert {"ravdess-01", "crema_d-1001", "crema_d-1002"} <= {fold.id for fold in folds}


def test_speaker_folds_maps_every_speaker_to_its_fold(fake_corpora: Config) -> None:
    prepare.make_folds(fake_corpora)

    folds = prepare.speaker_folds(fake_corpora)

    assert len(folds) == 24 + 2
    assert set(folds.values()) == set(range(fake_corpora.data.n_folds))


def test_list_clips_keeps_only_the_configured_emotions(fake_corpora: Config) -> None:
    prepare.make_folds(fake_corpora)

    clips = prepare.list_clips(fake_corpora)

    assert [(clip.speaker, clip.emotion) for clip in clips] == [
        ("ravdess-01", Emotion.ANGER),
        ("ravdess-02", Emotion.SADNESS),
        ("crema_d-1001", Emotion.ANGER),
        ("crema_d-1002", Emotion.HAPPINESS),
    ]
    assert clips[0].path == PurePosixPath("raw/ravdess/Actor_01/03-01-05-01-01-01-01.wav")


def test_list_clips_refuses_a_speaker_without_fold(fake_corpora: Config) -> None:
    prepare.make_folds(fake_corpora)
    folds = read_table(fake_corpora.data.folds_file, FoldAssignment)
    write_table(
        fake_corpora.data.folds_file,
        FoldAssignment,
        [fold for fold in folds if fold.id != "crema_d-1002"],
    )

    with pytest.raises(ValueError, match="has no fold for crema_d-1002"):
        prepare.list_clips(fake_corpora)


def test_list_clips_reports_a_corpus_with_no_audio(fake_corpora: Config) -> None:
    prepare.make_folds(fake_corpora)
    for wav in (fake_corpora.data.root / "raw" / "ravdess").rglob("*.wav"):
        wav.unlink()

    with pytest.raises(FileNotFoundError, match="no ravdess audio"):
        prepare.list_clips(fake_corpora)


def test_list_clips_names_a_file_it_cannot_read(fake_corpora: Config) -> None:
    prepare.make_folds(fake_corpora)
    (fake_corpora.data.root / "raw" / "crema_d" / "AudioWAV" / "1001_DFA_BOR_XX.wav").touch()

    with pytest.raises(ValueError, match=r"cannot read the labels of .*1001_DFA_BOR_XX\.wav"):
        prepare.list_clips(fake_corpora)


def test_prepare_data_downloads_every_corpus_then_counts_the_clips(
    fake_corpora: Config, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    downloaded: list[Path] = []
    for reader in (ravdess, crema_d):
        monkeypatch.setattr(reader, "download", downloaded.append)
    prepare.make_folds(fake_corpora)

    with caplog.at_level(logging.INFO):
        prepare.prepare_data(fake_corpora)

    assert downloaded == [
        prepare.corpus_dir(fake_corpora, corpus) for corpus in fake_corpora.data.corpora
    ]
    assert "Found 4 clips with a configured emotion" in caplog.messages
