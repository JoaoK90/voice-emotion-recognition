import logging
import shutil
from pathlib import PurePosixPath

import numpy as np
import pytest

from voice_emotion.config import Config
from voice_emotion.data.prepare import list_clips
from voice_emotion.waveforms import cache_audio, open_store, open_store_for


def test_cache_holds_every_clip_at_the_feature_rate(audio_corpora: Config) -> None:
    cache_audio(audio_corpora)

    store = open_store(audio_corpora)
    lengths = {clip.path.name: len(store[clip.path]) for clip in list_clips(audio_corpora)}
    assert lengths == {
        "03-01-05-01-01-01-01.wav": 16_000,  # 1 s at 48 kHz, resampled
        "03-01-04-02-01-02-02.wav": 48_000,  # 3 s
        "1001_DFA_ANG_XX.wav": 24_000,  # 1.5 s at 16 kHz
        "1002_IEO_HAP_LO.wav": 40_000,  # 2.5 s
    }


def test_cached_waveform_matches_the_source_within_16_bit_precision(audio_corpora: Config) -> None:
    cache_audio(audio_corpora)
    clip = list_clips(audio_corpora)[-1]

    waveform = open_store(audio_corpora)[clip.path]

    assert waveform.dtype == np.float32
    assert np.abs(waveform).max() == pytest.approx(0.5, abs=1e-3)


def test_cache_audio_skips_the_work_when_the_cache_is_complete(
    audio_corpora: Config, caplog: pytest.LogCaptureFixture
) -> None:
    cache_audio(audio_corpora)

    with caplog.at_level(logging.INFO):
        cache_audio(audio_corpora)

    assert caplog.messages == [
        f"The audio cache in {audio_corpora.data.root / 'cache' / 'audio-16000hz'}"
        " already holds all 4 clips"
    ]


def test_an_interrupted_rebuild_leaves_no_index(
    audio_corpora: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_audio(audio_corpora)
    # A new clip makes the cache incomplete, so the next call rebuilds it.
    actor = audio_corpora.data.root / "raw" / "ravdess" / "Actor_01"
    shutil.copy(actor / "03-01-05-01-01-01-01.wav", actor / "03-01-03-01-01-01-01.wav")

    def full_disk(*args: object, **kwargs: object) -> None:
        msg = "no space left on device"
        raise OSError(msg)

    monkeypatch.setattr("numpy.save", full_disk)
    with pytest.raises(OSError, match="no space left"):
        cache_audio(audio_corpora)

    with pytest.raises(FileNotFoundError, match="run `voice-emotion cache-audio` first"):
        open_store(audio_corpora)


def test_open_store_asks_to_build_a_missing_cache(audio_corpora: Config) -> None:
    with pytest.raises(FileNotFoundError, match="run `voice-emotion cache-audio` first"):
        open_store(audio_corpora)


def test_open_store_for_names_a_clip_the_cache_lacks(audio_corpora: Config) -> None:
    cache_audio(audio_corpora)
    clips = list_clips(audio_corpora)
    stranger = clips[0].model_copy(update={"path": PurePosixPath("raw/ravdess/new.wav")})

    with pytest.raises(ValueError, match=r"lacks 1 clips, for example raw/ravdess/new\.wav"):
        open_store_for(audio_corpora, [*clips, stranger])
