import logging
import shutil
from pathlib import Path, PurePosixPath

import numpy as np
import pytest
import soundfile

from tests.conftest import tone
from voice_emotion.audio import (
    cache_audio,
    fit_length,
    length_slack,
    load_audio,
    open_store,
    open_store_for,
    windows,
)
from voice_emotion.clips import list_clips
from voice_emotion.config import Config


def test_load_audio_mixes_down_and_resamples_to_the_target_rate(tmp_path: Path) -> None:
    path = tmp_path / "stereo.wav"
    left, right = tone(1.0, 48_000), np.zeros(48_000, dtype=np.float32)
    soundfile.write(path, np.stack([left, right], axis=1), 48_000)

    waveform = load_audio(path, 16_000)

    assert waveform.dtype == np.float32
    assert waveform.shape == (16_000,)
    # Averaging with a silent channel halves the amplitude: 0.5 becomes 0.25.
    assert np.abs(waveform[1_000:-1_000]).max() == pytest.approx(0.25, abs=0.01)


def test_load_audio_keeps_a_file_already_at_the_target_rate(tmp_path: Path) -> None:
    path = tmp_path / "mono.wav"
    soundfile.write(path, tone(0.5, 16_000), 16_000, subtype="FLOAT")

    np.testing.assert_array_equal(load_audio(path, 16_000), tone(0.5, 16_000))


def test_fit_length_crops_a_long_clip_from_the_offset() -> None:
    waveform = np.arange(10, dtype=np.float32)

    np.testing.assert_array_equal(fit_length(waveform, 4, offset=3), [3, 4, 5, 6])


def test_fit_length_pads_a_short_clip_with_silence_around_it() -> None:
    waveform = np.ones(3, dtype=np.float32)

    np.testing.assert_array_equal(fit_length(waveform, 6, offset=2), [0, 0, 1, 1, 1, 0])


@pytest.mark.parametrize(("n_samples", "slack"), [(10, 6), (3, 1), (4, 0)])
def test_length_slack_is_the_room_to_move_either_way(n_samples: int, slack: int) -> None:
    assert length_slack(n_samples, 4) == slack


@pytest.mark.parametrize("offset", [-1, 7])
def test_fit_length_refuses_an_offset_outside_the_slack(offset: int) -> None:
    with pytest.raises(ValueError, match=r"outside 0\.\.6"):
        fit_length(np.zeros(10, dtype=np.float32), 4, offset)


def test_a_short_recording_gives_one_centred_window() -> None:
    (window,) = windows(np.ones(4, dtype=np.float32), 10)

    assert window.tolist() == [0, 0, 0, 1, 1, 1, 1, 0, 0, 0]


def test_a_long_recording_gives_half_overlapping_windows_up_to_its_end() -> None:
    waveform = np.arange(25, dtype=np.float32)

    cut = windows(waveform, 10)

    assert [int(window[0]) for window in cut] == [0, 5, 10, 15]
    assert cut[-1][-1] == 24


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
