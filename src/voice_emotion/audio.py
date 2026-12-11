"""Audio files in, mono float32 waveforms out, and the cache that holds every clip.

Every stage works on the same waveform format: one channel, float32 samples in
[-1, 1], at the sample rate of the feature config.

``voice-emotion cache-audio`` decodes and resamples every clip once, so
training never reads WAV files. The cache is a folder under the data root with
two files. ``samples.npy`` holds all clips one after another as 16-bit
integers, the precision of the source recordings. ``index.csv`` gives the start
and length of each clip in that array. For both corpora this is about 0.7 GB.
The index is written last, so a build that stops halfway leaves no index, and
the next one starts over.
"""

import logging
import math
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import numpy as np
import soundfile
from numpy.typing import NDArray
from pydantic import NonNegativeInt, PositiveInt
from scipy.signal import resample_poly

from voice_emotion.clips import list_clips
from voice_emotion.config import Config
from voice_emotion.corpora import Clip, Record, read_table, write_table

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


_SAMPLES = "samples.npy"
_INDEX = "index.csv"
_INT16_SCALE = 32767
_PARALLEL_DECODES = 8

log = logging.getLogger(__name__)


class CachedClip(Record):
    """Where one clip sits in the cached sample array."""

    path: PurePosixPath
    start: NonNegativeInt
    length: PositiveInt


class WaveformStore:
    """Read-only access to the cached waveforms, by clip path."""

    def __init__(self, samples: NDArray[np.int16], index: Iterable[CachedClip]) -> None:
        self._samples = samples
        self._spans = {entry.path: (entry.start, entry.length) for entry in index}

    def __contains__(self, path: PurePosixPath) -> bool:
        return path in self._spans

    def __getitem__(self, path: PurePosixPath) -> Waveform:
        start, length = self._spans[path]
        return self._samples[start : start + length].astype(np.float32) / np.float32(_INT16_SCALE)


def cache_dir(config: Config) -> Path:
    """Folder of the cache. Its name holds the sample rate, so a new rate gets a new cache."""
    return config.data.root / "cache" / f"audio-{config.features.sample_rate}hz"


def cache_audio(config: Config) -> None:
    """Decode and resample every clip of the experiment into the cache.

    Nothing is done when the cache already holds every clip.
    """
    clips = list_clips(config)
    folder = cache_dir(config)
    if (folder / _INDEX).exists() and _missing(open_store(config), clips) == []:
        log.info("The audio cache in %s already holds all %d clips", folder, len(clips))
        return
    log.info("Decoding %d clips at %d Hz", len(clips), config.features.sample_rate)
    with ThreadPoolExecutor(max_workers=_PARALLEL_DECODES) as pool:
        waveforms = list(
            pool.map(
                lambda clip: load_audio(config.data.root / clip.path, config.features.sample_rate),
                clips,
            )
        )
    lengths = [len(waveform) for waveform in waveforms]
    starts = np.cumsum([0, *lengths[:-1]])
    samples = np.concatenate(waveforms)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / _INDEX).unlink(missing_ok=True)
    np.save(folder / _SAMPLES, _to_int16(samples))
    index = [
        CachedClip(path=clip.path, start=int(start), length=length)
        for clip, start, length in zip(clips, starts, lengths, strict=True)
    ]
    write_table(folder / _INDEX, CachedClip, index)
    log.info(
        "Wrote %.1f hours of audio to %s", len(samples) / config.features.sample_rate / 3600, folder
    )


def open_store(config: Config) -> WaveformStore:
    """Open the cache written by :func:`cache_audio`, memory-mapped from disk."""
    folder = cache_dir(config)
    if not (folder / _INDEX).exists():
        msg = f"no audio cache in {folder}; run `voice-emotion cache-audio` first"
        raise FileNotFoundError(msg)
    samples = np.load(folder / _SAMPLES, mmap_mode="r")
    return WaveformStore(samples, read_table(folder / _INDEX, CachedClip))


def open_store_for(config: Config, clips: Iterable[Clip]) -> WaveformStore:
    """Open the cache and check that it holds every clip in ``clips``."""
    store = open_store(config)
    missing = _missing(store, clips)
    if missing:
        msg = (
            f"the audio cache lacks {len(missing)} clips, for example {missing[0]}; "
            "run `voice-emotion cache-audio` again"
        )
        raise ValueError(msg)
    return store


def _missing(store: WaveformStore, clips: Iterable[Clip]) -> list[PurePosixPath]:
    return [clip.path for clip in clips if clip.path not in store]


def _to_int16(samples: Waveform) -> NDArray[np.int16]:
    # Resampling can overshoot full scale by a hair, so clip before rounding.
    return np.round(np.clip(samples, -1, 1) * _INT16_SCALE).astype(np.int16)
