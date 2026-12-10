"""Read audio files as mono float32 waveforms and fit them to a fixed length.

Every stage after this one works on the same waveform format: one channel,
float32 samples in [-1, 1], at the sample rate of the feature config.
"""

import math
from pathlib import Path

import numpy as np
import soundfile
from numpy.typing import NDArray
from scipy.signal import resample_poly

Waveform = NDArray[np.float32]


def load_audio(path: Path, sample_rate: int) -> Waveform:
    """Decode an audio file, average its channels and resample it to ``sample_rate``.

    Resampling uses a polyphase filter with the exact integer ratio of the two
    rates (48 kHz to 16 kHz is 1/3), which also removes the frequencies above
    the new Nyquist limit.
    """
    samples, rate = soundfile.read(path, dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)
    if rate != sample_rate:
        divisor = math.gcd(rate, sample_rate)
        mono = resample_poly(mono, sample_rate // divisor, rate // divisor)
    return np.asarray(mono, dtype=np.float32)


def length_slack(n_samples: int, length: int) -> int:
    """How far a clip of ``n_samples`` can move inside a window of ``length``.

    It is the number of samples a long clip loses when cropped, or the amount
    of silence a short clip gets when padded. Offsets passed to
    :func:`fit_length` go from 0 to this value.
    """
    return abs(n_samples - length)


def fit_length(waveform: Waveform, length: int, offset: int) -> Waveform:
    """Crop or pad ``waveform`` to exactly ``length`` samples.

    A longer clip keeps the samples that start at ``offset``. A shorter clip is
    placed ``offset`` samples into a silent window. Random offsets shift the
    speech in time during training; evaluation uses the middle offset.
    """
    slack = length_slack(len(waveform), length)
    if not 0 <= offset <= slack:
        msg = f"offset {offset} is outside 0..{slack}"
        raise ValueError(msg)
    if len(waveform) >= length:
        return waveform[offset : offset + length]
    padded = np.zeros(length, dtype=np.float32)
    padded[offset : offset + len(waveform)] = waveform
    return padded


def windows(waveform: Waveform, length: int) -> NDArray[np.float32]:
    """Cut a recording into windows of exactly ``length`` samples, ``[windows, length]``.

    A recording no longer than ``length`` gives one window, centred and padded
    with silence as in evaluation. A longer one gives windows that overlap by
    half and cover it to the last sample.
    """
    if len(waveform) <= length:
        return fit_length(waveform, length, length_slack(len(waveform), length) // 2)[None]
    last = len(waveform) - length
    starts = sorted({*range(0, last, length // 2), last})
    return np.stack([waveform[start : start + length] for start in starts])
