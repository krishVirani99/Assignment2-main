import numpy as np
import pytest

from numcompute_stream.tree import DecisionTreeClassifier


def test_decision_tree_fits_simple_threshold_problem():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    tree = DecisionTreeClassifier(max_depth=2).fit(X, y)
    assert np.array_equal(tree.predict(X), y)


def test_decision_tree_partial_fit_predict_shape():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    tree = DecisionTreeClassifier(max_depth=2)
    tree.partial_fit(X[:2], y[:2], classes=np.array([0, 1]))
    tree.partial_fit(X[2:], y[2:])
    pred = tree.predict(X)
    assert pred.shape == (4,)


def test_decision_tree_handles_nan_values():
    X = np.array([[0.0], [np.nan], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    tree = DecisionTreeClassifier(max_depth=2).fit(X, y)
    pred = tree.predict(np.array([[np.nan], [3.0]]))
    assert pred.shape == (2,)


def test_decision_tree_tie_majority_uses_smallest_class():
    X = np.array([[0.0], [0.0]])
    y = np.array([1, 0])
    tree = DecisionTreeClassifier(max_depth=0).fit(X, y)
    assert tree.predict(np.array([[0.0]]))[0] == 0


def test_decision_tree_rejects_predict_before_fit():
    with pytest.raises(RuntimeError):
        DecisionTreeClassifier().predict(np.ones((2, 1)))


def test_decision_tree_rejects_bad_shape():
    tree = DecisionTreeClassifier().fit(np.ones((3, 2)), np.array([0, 1, 1]))
    with pytest.raises(ValueError):
        tree.predict(np.ones((3, 3)))
