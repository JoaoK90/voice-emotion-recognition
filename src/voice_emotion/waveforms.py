"""Cache of every clip, decoded and resampled once, so training never reads WAV files.

The cache is a folder under the data root with two files. ``samples.npy`` holds
all clips one after another as 16-bit integers, the precision of the source
recordings. ``index.csv`` gives the start and length of each clip in that
array. For both corpora this is about 0.7 GB. The index is written last, so a
build that stops halfway leaves no index, and the next one starts over.
"""

import logging
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import numpy as np
from numpy.typing import NDArray
from pydantic import NonNegativeInt, PositiveInt

from voice_emotion.audio import Waveform, load_audio
from voice_emotion.config import Config
from voice_emotion.data.prepare import list_clips
from voice_emotion.data.records import Clip, Record, read_table, write_table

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
