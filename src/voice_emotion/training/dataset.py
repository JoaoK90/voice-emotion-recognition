"""Turn a list of clips into batches of fixed-length waveforms and class indices."""

from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from voice_emotion.audio import fit_length, length_slack
from voice_emotion.data.records import Clip
from voice_emotion.emotions import Emotion
from voice_emotion.evaluation import Indices
from voice_emotion.waveforms import WaveformStore

Item = tuple[Tensor, int]


class ClipDataset(Dataset[Item]):
    """Clips cropped or padded to ``length`` samples, each with its class index.

    With ``random_shift`` every read takes a new random offset, which moves the
    speech in time (slide 17); otherwise the clip is centred, so evaluation
    always sees the same samples. Offsets come from PyTorch's random
    generator, which the training seed fixes.
    """

    def __init__(
        self,
        store: WaveformStore,
        clips: Sequence[Clip],
        labels: Sequence[Emotion],
        length: int,
        *,
        random_shift: bool,
    ) -> None:
        self.store = store
        self.clips = list(clips)
        self.length = length
        self.random_shift = random_shift
        self.targets: Indices = np.array([labels.index(clip.emotion) for clip in clips])

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, index: int) -> Item:
        waveform = self.store[self.clips[index].path]
        slack = length_slack(len(waveform), self.length)
        offset = int(torch.randint(slack + 1, ())) if self.random_shift else slack // 2
        return torch.from_numpy(fit_length(waveform, self.length, offset)), int(self.targets[index])


def loader(dataset: ClipDataset, batch_size: int, *, shuffle: bool) -> DataLoader[Item]:
    """Batches of ``(waveforms [batch, samples], targets [batch])``.

    They are read in the main process: slicing the cached array is cheap, so
    worker processes would mostly add start-up time.
    """
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
