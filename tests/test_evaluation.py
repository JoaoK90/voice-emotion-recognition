import numpy as np
import pytest

from voice_emotion.evaluation import confusion_matrix, score


def _indices(*values: int) -> np.ndarray:
    return np.array(values, dtype=np.int64)


def test_confusion_matrix_counts_true_rows_against_predicted_columns() -> None:
    matrix = confusion_matrix(_indices(0, 0, 1, 2), _indices(0, 1, 1, 1), n_classes=3)

    np.testing.assert_array_equal(matrix, [[1, 1, 0], [0, 1, 0], [0, 1, 0]])


def test_scores_of_a_hand_worked_example() -> None:
    # Class 0: 3 clips, 2 right. Class 1: 1 clip, right. Class 2: 2 clips, none right.
    targets = _indices(0, 0, 0, 1, 2, 2)
    predicted = _indices(0, 0, 1, 1, 1, 0)

    scores = score(targets, predicted, n_classes=3)

    assert scores.uar == pytest.approx((2 / 3 + 1 + 0) / 3)
    assert scores.accuracy == pytest.approx(3 / 6)
    # F1 per class: 2*2/(3+3), 2*1/(1+3), 0.
    assert scores.macro_f1 == pytest.approx((4 / 6 + 2 / 4 + 0) / 3)
    assert scores.confusion == [[2, 1, 0], [0, 1, 0], [1, 1, 0]]


def test_uar_ignores_class_imbalance_where_accuracy_does_not() -> None:
    targets = _indices(*[0] * 9, 1)
    always_zero = np.zeros(10, dtype=np.int64)

    scores = score(targets, always_zero, n_classes=2)

    assert scores.accuracy == pytest.approx(0.9)
    assert scores.uar == pytest.approx(0.5)


def test_score_refuses_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="3 targets but 2 predictions"):
        score(_indices(0, 1, 1), _indices(0, 1), n_classes=2)


def test_score_refuses_an_empty_set() -> None:
    with pytest.raises(ValueError, match="empty set of predictions"):
        score(_indices(), _indices(), n_classes=2)
