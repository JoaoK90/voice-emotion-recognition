"""The log-mel front-end, written as the first layer of every network.

Because the spectrogram is computed inside the model, training, evaluation and
the demo all run this one implementation. The steps follow slide 9: a short-time
Fourier transform with a 25 ms Hann window every 10 ms, power spectrum, 64 mel
bands, decibels. Each image is then standardised on its own, so the overall
loudness of a recording does not reach the network.
"""

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from voice_emotion.config import FeatureConfig

# Slaney's mel scale, as in librosa and the Auditory Toolbox: linear below
# 1 kHz (3 mels per 200 Hz), logarithmic above.
_LINEAR_HZ_PER_MEL = 200 / 3
_LOG_START_HZ = 1000.0
_LOG_START_MEL = _LOG_START_HZ / _LINEAR_HZ_PER_MEL
_LOG_STEP = np.log(6.4) / 27
# Power below this is treated as silence before taking decibels (librosa's amin).
_POWER_FLOOR = 1e-10
# Keeps a silent input, whose image is constant, from dividing by zero.
_STD_FLOOR = 1e-5
_DECIBELS_PER_DECADE = 10


def _hz_to_mel(hz: NDArray[np.float64]) -> NDArray[np.float64]:
    linear = hz / _LINEAR_HZ_PER_MEL
    logarithmic = _LOG_START_MEL + np.log(np.maximum(hz, _LOG_START_HZ) / _LOG_START_HZ) / _LOG_STEP
    return np.where(hz < _LOG_START_HZ, linear, logarithmic)


def _mel_to_hz(mel: NDArray[np.float64]) -> NDArray[np.float64]:
    linear = mel * _LINEAR_HZ_PER_MEL
    logarithmic = _LOG_START_HZ * np.exp(
        _LOG_STEP * (np.maximum(mel, _LOG_START_MEL) - _LOG_START_MEL)
    )
    return np.where(mel < _LOG_START_MEL, linear, logarithmic)


def _band_edges(sample_rate: int, n_mels: int) -> NDArray[np.float64]:
    # Band i rises from edges[i], peaks at edges[i + 1] and falls to edges[i + 2].
    top_mel = float(_hz_to_mel(np.array(sample_rate / 2)))
    return _mel_to_hz(np.linspace(0, top_mel, n_mels + 2))


def mel_band_centres(sample_rate: int, n_mels: int) -> NDArray[np.float64]:
    """Peak frequency in hertz of each mel band, lowest first, for labelling an image."""
    return _band_edges(sample_rate, n_mels)[1:-1]


def mel_filterbank(sample_rate: int, n_fft: int, n_mels: int) -> NDArray[np.float32]:
    """Triangular filters from 0 Hz to the Nyquist frequency, shape ``[n_mels, n_fft // 2 + 1]``.

    The filters are evenly spaced on the mel scale and each one is divided by
    its width in hertz, so a wide high band does not weigh more than a narrow
    low one. This matches ``librosa.filters.mel`` with its default options.
    """
    edges = _band_edges(sample_rate, n_mels)
    bins = np.linspace(0, sample_rate / 2, n_fft // 2 + 1)
    rising = (bins - edges[:-2, None]) / np.diff(edges)[:-1, None]
    falling = (edges[2:, None] - bins) / np.diff(edges)[1:, None]
    triangles = np.maximum(0, np.minimum(rising, falling))
    return (triangles * 2 / (edges[2:] - edges[:-2])[:, None]).astype(np.float32)


class LogMel(nn.Module):
    """Waveforms ``[batch, samples]`` to standardised log-mel images ``[batch, mels, frames]``.

    Frames are centred on multiples of the hop, so a clip of ``n`` samples gives
    ``1 + n // hop`` frames, 301 for 3 s. Any length above half a window works,
    which lets the demo pass a whole recording. The layer has no trainable
    weights, and its window and filters are rebuilt from the config rather
    than saved with the model.
    """

    def __init__(self, features: FeatureConfig) -> None:
        super().__init__()
        self.n_fft = features.window_samples
        self.hop = features.hop_samples
        self.window: Tensor
        self.filters: Tensor
        self.register_buffer("window", torch.hann_window(self.n_fft), persistent=False)
        filters = mel_filterbank(features.sample_rate, self.n_fft, features.n_mels)
        self.register_buffer("filters", torch.from_numpy(filters), persistent=False)

    def forward(self, waveforms: Tensor) -> Tensor:
        """Compute the images in float32, even under mixed precision."""
        with torch.autocast(waveforms.device.type, enabled=False):
            spectrum = torch.stft(
                waveforms.float(),
                n_fft=self.n_fft,
                hop_length=self.hop,
                window=self.window,
                center=True,
                pad_mode="reflect",
                return_complex=True,
            )
            mel = self.filters @ spectrum.abs().square()
            decibels = _DECIBELS_PER_DECADE * torch.log10(mel.clamp(min=_POWER_FLOOR))
            mean = decibels.mean(dim=(1, 2), keepdim=True)
            std = decibels.std(dim=(1, 2), keepdim=True)
            return (decibels - mean) / std.clamp(min=_STD_FLOOR)
