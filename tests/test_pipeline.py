import numpy as np
import pytest

from numcompute_stream.ensemble import BaggingClassifier
from numcompute_stream.pipeline import StreamingPipeline
from numcompute_stream.preprocessing import StandardScaler
from numcompute_stream.tree import DecisionTreeClassifier


def test_streaming_pipeline_partial_fit_and_predict():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    pipe = StreamingPipeline(StandardScaler(), DecisionTreeClassifier(max_depth=2))
    pipe.partial_fit(X[:2], y[:2], classes=np.array([0, 1]))
    pipe.partial_fit(X[2:], y[2:])
    assert pipe.predict(X).shape == y.shape


def test_streaming_pipeline_updates_metrics():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    pipe = StreamingPipeline(StandardScaler(), BaggingClassifier(n_estimators=3, random_state=1))
    pipe.partial_fit(X, y)
    metrics = pipe.update_metrics(X, y)
    assert "accuracy" in metrics
    assert len(pipe.history_) == 1


def test_streaming_pipeline_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        StreamingPipeline().predict(np.ones((2, 2)))


def test_streaming_pipeline_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        StreamingPipeline().partial_fit(np.ones((3, 2)), np.ones(2))
