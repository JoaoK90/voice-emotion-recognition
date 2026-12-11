"""``voice-emotion train``: train one model on one or more rounds of the speaker folds.

For round ``k`` the model trains on three folds, picks its best epoch on fold
``k + 1`` and is scored once on fold ``k``, whose speakers it never heard.

The training loop does not depend on the architecture: the model is any
module that maps waveforms to class scores, and its settings only bring the
learning rate.
"""

import logging
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from voice_emotion import evaluation
from voice_emotion.audio import WaveformStore, fit_length, length_slack, open_store_for
from voice_emotion.clips import Split, list_clips, speaker_folds, split_clips, validation_fold
from voice_emotion.config import Config, Emotion, TrainingConfig
from voice_emotion.corpora import Clip
from voice_emotion.evaluation import EpochLog, Indices, Predictions, Scores, score
from voice_emotion.models import EmotionNet, build_model, model_config

Item = tuple[Tensor, int]

log = logging.getLogger(__name__)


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


def class_weights(targets: Indices, n_classes: int) -> Tensor:
    """Loss weight of each class, inversely proportional to its number of clips.

    The weights average to one over the clips, so the loss keeps its scale.
    """
    counts = np.bincount(targets, minlength=n_classes)
    if (counts == 0).any():
        missing = np.flatnonzero(counts == 0).tolist()
        msg = f"classes {missing} have no training clip"
        raise ValueError(msg)
    return torch.tensor(len(targets) / (n_classes * counts), dtype=torch.float32)


def _autocast(device: torch.device, training: TrainingConfig) -> torch.autocast:
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=training.mixed_precision)


@torch.no_grad()
def predict(
    model: nn.Module, batches: DataLoader[Item], device: torch.device, training: TrainingConfig
) -> Predictions:
    """Run the model in evaluation mode over every batch, in order."""
    model.eval()
    probabilities, targets = [], []
    for waveforms, batch_targets in batches:
        with _autocast(device, training):
            scores = model(waveforms.to(device, non_blocking=True))
        probabilities.append(scores.float().softmax(dim=1).cpu().numpy())
        targets.append(batch_targets.numpy())
    return Predictions(np.concatenate(probabilities), np.concatenate(targets))


def _train_epoch(
    model: nn.Module,
    batches: DataLoader[Item],
    optimizer: torch.optim.Optimizer,
    loss_function: nn.Module,
    training: TrainingConfig,
) -> float:
    device = next(model.parameters()).device
    model.train()
    total, count = 0.0, 0
    for waveforms, targets in batches:
        with _autocast(device, training):
            scores = model(waveforms.to(device, non_blocking=True))
        loss = loss_function(scores.float(), targets.to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(targets)
        count += len(targets)
    return total / count


def fit(
    model: nn.Module,
    train_batches: DataLoader[Item],
    validation_batches: DataLoader[Item],
    learning_rate: float,
    weights: Tensor,
    training: TrainingConfig,
) -> list[EpochLog]:
    """Train with AdamW and a cosine learning rate, keeping the epoch with the best validation UAR.

    Training stops after ``training.patience`` epochs without a better UAR.
    On return the model holds the weights of the best epoch.
    """
    device = next(model.parameters()).device
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=training.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=training.max_epochs)
    loss_function = nn.CrossEntropyLoss(weight=weights.to(device))
    history: list[EpochLog] = []
    best_uar, best_at, best_state = -1.0, 0, _snapshot(model)
    for epoch in range(1, training.max_epochs + 1):
        start = time.perf_counter()
        train_loss = _train_epoch(model, train_batches, optimizer, loss_function, training)
        validation = predict(model, validation_batches, device, training)
        uar = score(validation.targets, validation.predicted, len(weights)).uar
        history.append(
            EpochLog(
                epoch=epoch,
                train_loss=train_loss,
                validation_loss=validation.loss,
                validation_uar=uar,
                learning_rate=float(schedule.get_last_lr()[0]),
                seconds=time.perf_counter() - start,
            )
        )
        schedule.step()
        log.info("epoch %3d  train loss %.3f  validation UAR %.3f", epoch, train_loss, uar)
        if uar > best_uar:
            best_uar, best_at, best_state = uar, epoch, _snapshot(model)
        elif epoch - best_at >= training.patience:
            break
    model.load_state_dict(best_state)
    return history


def best_epoch(history: list[EpochLog]) -> EpochLog:
    """The first epoch with the highest validation UAR, the one whose weights are kept."""
    return max(history, key=lambda row: row.validation_uar)


def _snapshot(model: nn.Module) -> dict[str, Tensor]:
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def resolve_device(training: TrainingConfig) -> torch.device:
    """The configured device, or an error when it is a GPU that PyTorch cannot see."""
    if training.device == "cuda" and not torch.cuda.is_available():
        msg = (
            "training.device is cuda but PyTorch sees no GPU; install the GPU build "
            "with `uv sync --extra cu130` or set training.device to cpu"
        )
        raise RuntimeError(msg)
    return torch.device(training.device)


@dataclass(frozen=True)
class _Round:
    """One model trained on one round of the folds."""

    config: Config
    model: str
    test_fold: int
    device: torch.device

    @property
    def validation_fold(self) -> int:
        return validation_fold(self.test_fold, self.config.data.n_folds)


def train(config: Config, model: str, test_folds: Iterable[int]) -> list[Path]:
    """Train ``model`` once per test fold and return the run folders."""
    model_config(config, model)  # an unknown name fails before any data is read
    device = resolve_device(config.training)
    clips = list_clips(config)
    store = open_store_for(config, clips)
    folds = speaker_folds(config)
    return [
        _train_round(_Round(config, model, test_fold, device), clips, folds, store)
        for test_fold in test_folds
    ]


def _train_round(
    round_: _Round, clips: list[Clip], folds: Mapping[str, int], store: WaveformStore
) -> Path:
    config = round_.config
    started = evaluation.now()
    folder = evaluation.run_dir(config.training.runs_dir, round_.model, round_.test_fold, started)
    evaluation.write_config(folder, config)
    commit, dirty = evaluation.git_state()
    log.info("Training %s with test fold %d in %s", round_.model, round_.test_fold, folder)

    torch.manual_seed(config.training.seed)
    split = split_clips(clips, folds, round_.test_fold, config.data.n_folds)
    train_set, validation_set, test_set = _datasets(config, store, split)
    model = build_model(config, round_.model).to(round_.device)
    history = _fit(round_, model, train_set, validation_set)
    validation, test = (_predict(round_, model, part) for part in (validation_set, test_set))
    metrics = evaluation.RunMetrics(
        labels=config.labels, validation=_score(round_, validation), test=_score(round_, test)
    )
    info = evaluation.RunInfo(
        model=round_.model,
        test_fold=round_.test_fold,
        validation_fold=round_.validation_fold,
        git_commit=commit,
        git_dirty=dirty,
        torch_version=torch.__version__,
        device=_device_name(round_.device),
        train_clips=len(split.train),
        validation_clips=len(split.validation),
        test_clips=len(split.test),
        best_epoch=best_epoch(history).epoch,
        started=started,
        finished=evaluation.now(),
    )
    evaluation.write_results(folder, info, history, metrics, (split.test, test), model)
    log.info("Test UAR %.3f, accuracy %.3f", metrics.test.uar, metrics.test.accuracy)
    return folder


def _datasets(
    config: Config, store: WaveformStore, split: Split
) -> tuple[ClipDataset, ClipDataset, ClipDataset]:
    """Training clips get random time shifts; validation and test clips are centred."""

    def dataset(clips: list[Clip], *, random_shift: bool) -> ClipDataset:
        length = config.features.clip_samples
        return ClipDataset(store, clips, config.labels, length, random_shift=random_shift)

    return (
        dataset(split.train, random_shift=True),
        dataset(split.validation, random_shift=False),
        dataset(split.test, random_shift=False),
    )


def _fit(
    round_: _Round, model: EmotionNet, train_set: ClipDataset, validation_set: ClipDataset
) -> list[EpochLog]:
    training = round_.config.training
    n_classes = len(round_.config.labels)
    weights = (
        class_weights(train_set.targets, n_classes)
        if training.balance_classes
        else torch.ones(n_classes)
    )
    return fit(
        model,
        loader(train_set, training.batch_size, shuffle=True),
        loader(validation_set, training.batch_size, shuffle=False),
        model_config(round_.config, round_.model).learning_rate,
        weights,
        training,
    )


def _predict(round_: _Round, model: EmotionNet, dataset: ClipDataset) -> Predictions:
    training = round_.config.training
    batches = loader(dataset, training.batch_size, shuffle=False)
    return predict(model, batches, round_.device, training)


def _score(round_: _Round, predictions: Predictions) -> Scores:
    return score(predictions.targets, predictions.predicted, len(round_.config.labels))


def _device_name(device: torch.device) -> str:
    return torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
