import numpy as np
import pytest

from numcompute_stream.preprocessing import MinMaxScaler, MissingValueImputer, StandardScaler


def test_mean_imputer_replaces_nan_with_column_mean():
    X = np.array([[1.0, np.nan], [3.0, 5.0], [5.0, 7.0]])
    transformed = MissingValueImputer().fit_transform(X)
    assert np.isfinite(transformed).all()
    assert transformed[0, 1] == 6.0


def test_constant_imputer_uses_fill_value():
    X = np.array([[np.nan, 1.0]])
    transformed = MissingValueImputer(strategy="constant", fill_value=-1).fit_transform(X)
    assert transformed[0, 0] == -1


def test_standard_scaler_streaming_mean_close_to_zero():
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    scaler = StandardScaler()
    scaler.partial_fit(X[:2])
    scaler.partial_fit(X[2:])
    transformed = scaler.transform(X)
    assert np.allclose(transformed.mean(axis=0), np.zeros(2), atol=1e-7)


def test_minmax_scaler_range():
    X = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    transformed = MinMaxScaler().fit_transform(X)
    assert np.allclose(transformed.min(axis=0), np.zeros(2))
    assert np.allclose(transformed.max(axis=0), np.ones(2))


def test_preprocessor_rejects_transform_before_fit():
    with pytest.raises(RuntimeError):
        StandardScaler().transform(np.ones((2, 2)))


def test_preprocessor_rejects_shape_mismatch():
    scaler = StandardScaler().fit(np.ones((2, 2)))
    with pytest.raises(ValueError):
        scaler.transform(np.ones((2, 3)))
