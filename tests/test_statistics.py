import numpy as np
import pytest

from numcompute_stream.statistics import RunningStats, class_counts, safe_nanmean, safe_nanstd


def test_running_stats_matches_numpy_mean_after_chunks():
    X1 = np.array([[1.0, 2.0], [3.0, 4.0]])
    X2 = np.array([[5.0, 6.0]])
    stats = RunningStats().update(X1).update(X2)
    assert np.allclose(stats.mean, np.array([3.0, 4.0]))


def test_running_stats_ignores_nans():
    X = np.array([[1.0, np.nan], [3.0, 4.0], [np.nan, 6.0]])
    stats = RunningStats().update(X)
    assert np.allclose(stats.mean, np.array([2.0, 5.0]))


def test_running_stats_zero_variance_std_is_safe():
    X = np.ones((5, 2))
    stats = RunningStats().update(X)
    assert np.allclose(stats.variance, np.zeros(2))
    assert np.allclose(stats.std, np.ones(2))


def test_running_stats_rejects_feature_mismatch():
    stats = RunningStats().update(np.ones((2, 2)))
    with pytest.raises(ValueError):
        stats.update(np.ones((2, 3)))


def test_safe_nanmean_and_nanstd_defaults():
    X = np.array([[np.nan, 2.0], [np.nan, 2.0]])
    assert np.allclose(safe_nanmean(X), np.array([0.0, 2.0]))
    assert np.allclose(safe_nanstd(X), np.array([1.0, 1.0]))


def test_class_counts_returns_sorted_counts():
    classes, counts = class_counts(np.array([1, 0, 1, 2, 2, 2]))
    assert np.array_equal(classes, np.array([0, 1, 2]))
    assert np.array_equal(counts, np.array([1, 2, 3]))
