"""The training loop shared by every model, and batch prediction.

Nothing here depends on the architecture: the model is any module that maps
waveforms to class scores, and its settings only bring the learning rate.
"""

import logging
import time
from typing import NamedTuple

import numpy as np
import torch
from numpy.typing import NDArray
from pydantic import NonNegativeFloat, PositiveInt
from torch import Tensor, nn
from torch.utils.data import DataLoader

from voice_emotion.config import TrainingConfig
from voice_emotion.data.records import Record
from voice_emotion.evaluation import Indices, score
from voice_emotion.training.dataset import Item

log = logging.getLogger(__name__)


class EpochLog(Record):
    """One row of a run's training history."""

    epoch: PositiveInt
    train_loss: NonNegativeFloat
    validation_loss: NonNegativeFloat
    validation_uar: NonNegativeFloat
    learning_rate: NonNegativeFloat
    seconds: NonNegativeFloat


class Predictions(NamedTuple):
    """Class probabilities ``[clips, classes]`` and the true class of each clip."""

    probabilities: NDArray[np.float32]
    targets: Indices

    @property
    def predicted(self) -> Indices:
        """The most probable class of each clip."""
        return self.probabilities.argmax(axis=1)

    @property
    def loss(self) -> float:
        """Mean cross-entropy, with no class weights."""
        picked = self.probabilities[np.arange(len(self.targets)), self.targets]
        return float(-np.log(np.maximum(picked, np.finfo(np.float32).tiny)).mean())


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
