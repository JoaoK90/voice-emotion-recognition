"""Classification metrics, computed from class indices.

UAR (unweighted average recall, the mean of per-class recalls) is the main
number: neutral has half as many clips as the other emotions, and UAR gives
every class the same weight. Chance level is ``1 / classes`` whatever the
class balance.
"""

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

Indices = NDArray[np.int64]


class Scores(BaseModel):
    """The summary metrics of one set of predictions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    uar: float
    accuracy: float
    macro_f1: float
    # Rows are true classes, columns predicted classes, in label order.
    confusion: list[list[int]]


def confusion_matrix(targets: Indices, predicted: Indices, n_classes: int) -> Indices:
    """Count of clips for every (true class, predicted class) pair."""
    if targets.shape != predicted.shape:
        msg = f"{len(targets)} targets but {len(predicted)} predictions"
        raise ValueError(msg)
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(matrix, (targets, predicted), 1)
    return matrix


def _per_class(numerator: Indices, denominator: Indices) -> NDArray[np.float64]:
    # A class with no clips contributes 0 instead of NaN.
    return np.divide(numerator, denominator, out=np.zeros(len(numerator)), where=denominator > 0)


def score(targets: Indices, predicted: Indices, n_classes: int) -> Scores:
    """UAR, accuracy, macro F1 and the confusion matrix of class predictions."""
    if len(targets) == 0:
        msg = "cannot score an empty set of predictions"
        raise ValueError(msg)
    matrix = confusion_matrix(targets, predicted, n_classes)
    hits = np.diag(matrix)
    true_counts, predicted_counts = matrix.sum(axis=1), matrix.sum(axis=0)
    recall = _per_class(hits, true_counts)
    # F1 = 2TP / (2TP + FP + FN), and 2TP + FP + FN is the sum of both counts.
    f1 = _per_class(2 * hits, true_counts + predicted_counts)
    return Scores(
        uar=float(recall.mean()),
        accuracy=float(hits.sum() / matrix.sum()),
        macro_f1=float(f1.mean()),
        confusion=matrix.tolist(),
    )
