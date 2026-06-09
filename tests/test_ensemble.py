import numpy as np
import pytest

from numcompute_stream.ensemble import BaggingClassifier, RandomForestClassifier
from numcompute_stream.tree import DecisionTreeClassifier


def make_data():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [2, 2], [3, 3]], dtype=float)
    y = np.array([0, 0, 0, 1, 1, 1])
    return X, y


def test_bagging_classifier_fits_and_predicts():
    X, y = make_data()
    model = BaggingClassifier(n_estimators=3, random_state=0).fit(X, y)
    pred = model.predict(X)
    assert pred.shape == y.shape
    assert set(pred).issubset({0, 1})


def test_bagging_partial_fit_accumulates_stream():
    X, y = make_data()
    model = BaggingClassifier(n_estimators=3, random_state=0)
    model.partial_fit(X[:3], y[:3], classes=np.array([0, 1]))
    model.partial_fit(X[3:], y[3:])
    assert len(model.estimators_) == 3
    assert model.predict(X).shape == y.shape


def test_bagging_rejects_predict_before_fit():
    with pytest.raises(RuntimeError):
        BaggingClassifier().predict(np.ones((2, 2)))


def test_random_forest_classifier_runs():
    X, y = make_data()
    model = RandomForestClassifier(n_estimators=3, random_state=2).fit(X, y)
    assert model.predict(X).shape == y.shape


def test_bagging_validates_n_estimators():
    with pytest.raises(ValueError):
        BaggingClassifier(n_estimators=0)
