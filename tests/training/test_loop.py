import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from voice_emotion.config import Config, TrainingConfig
from voice_emotion.training.loop import Predictions, best_epoch, class_weights, fit, predict


@pytest.fixture
def cpu_training(default_config: Config) -> TrainingConfig:
    return default_config.training.model_copy(
        update={"device": "cpu", "mixed_precision": False, "max_epochs": 30, "patience": 3}
    )


def _separable(n: int = 64) -> DataLoader[tuple[torch.Tensor, int]]:
    """Two classes that the sign of the first input value separates."""
    generator = torch.Generator().manual_seed(0)
    inputs = torch.randn(n, 4, generator=generator)
    targets = (inputs[:, 0] > 0).long()
    return DataLoader(TensorDataset(inputs, targets), batch_size=16)  # type: ignore[arg-type]


def test_class_weights_are_inverse_frequencies_that_average_to_one() -> None:
    weights = class_weights(np.array([0, 0, 0, 1]), n_classes=2)

    torch.testing.assert_close(weights, torch.tensor([4 / 6, 4 / 2]))
    assert float((weights[torch.tensor([0, 0, 0, 1])]).mean()) == pytest.approx(1)


def test_class_weights_refuse_a_class_without_clips() -> None:
    with pytest.raises(ValueError, match=r"classes \[1\] have no training clip"):
        class_weights(np.array([0, 2]), n_classes=3)


def test_predictions_loss_is_the_mean_cross_entropy() -> None:
    predictions = Predictions(
        np.array([[0.5, 0.5], [0.25, 0.75]], dtype=np.float32), np.array([0, 1])
    )

    assert predictions.loss == pytest.approx(-(np.log(0.5) + np.log(0.75)) / 2)
    np.testing.assert_array_equal(predictions.predicted, [0, 1])


def test_fit_learns_a_separable_problem_and_keeps_the_best_epoch(
    cpu_training: TrainingConfig,
) -> None:
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    batches = _separable()

    history = fit(model, batches, batches, 0.1, torch.ones(2), cpu_training)

    best = best_epoch(history)
    assert best.validation_uar > 0.9
    kept = predict(model, batches, torch.device("cpu"), cpu_training)
    assert (kept.predicted == kept.targets).mean() == pytest.approx(best.validation_uar, abs=0.05)


def test_fit_stops_after_patience_epochs_without_progress(cpu_training: TrainingConfig) -> None:
    model = nn.Linear(4, 2)

    # A zero learning rate never improves on the first epoch.
    history = fit(model, _separable(), _separable(), 0.0, torch.ones(2), cpu_training)

    assert [row.epoch for row in history] == [1, 2, 3, 4]
    assert best_epoch(history).epoch == 1
