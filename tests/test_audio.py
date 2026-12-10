from pathlib import Path

import numpy as np
import pytest
import soundfile

from tests.conftest import tone
from voice_emotion.audio import fit_length, length_slack, load_audio, windows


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
