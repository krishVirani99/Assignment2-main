import numpy as np
import pytest

from numcompute_stream.metrics import (
    StreamingClassificationMetrics,
    StreamingRegressionMetrics,
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_f1,
)


def test_accuracy_score():
    assert accuracy_score(np.array([1, 0, 1]), np.array([1, 1, 1])) == pytest.approx(2 / 3)


def test_precision_recall_f1_macro_is_valid():
    precision, recall, f1 = precision_recall_f1(np.array([0, 1, 1]), np.array([0, 0, 1]))
    assert 0 <= precision <= 1
    assert 0 <= recall <= 1
    assert 0 <= f1 <= 1


def test_regression_metrics():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 4.0, 2.0])
    assert mean_absolute_error(y_true, y_pred) == pytest.approx(1.0)
    assert mean_squared_error(y_true, y_pred) == pytest.approx(5 / 3)


def test_streaming_classification_metrics_updates_history():
    tracker = StreamingClassificationMetrics()
    result1 = tracker.update(np.array([0, 1]), np.array([0, 0]))
    result2 = tracker.update(np.array([1, 1]), np.array([1, 1]))
    assert result1["accuracy"] == 0.5
    assert result2["accuracy"] == 0.75
    assert len(tracker.history_["accuracy"]) == 2


def test_streaming_regression_metrics_updates_incrementally():
    tracker = StreamingRegressionMetrics()
    tracker.update(np.array([1, 2]), np.array([2, 2]))
    tracker.update(np.array([3]), np.array([5]))
    assert tracker.mae == pytest.approx(1.0)
    assert tracker.mse == pytest.approx(5 / 3)


def test_metrics_reject_length_mismatch():
    with pytest.raises(ValueError):
        accuracy_score(np.array([1, 2]), np.array([1]))
