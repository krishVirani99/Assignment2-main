"""Streaming preprocessing components."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .statistics import RunningStats

Array = np.ndarray


def _validate_2d(X: Array) -> Array:
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2D array with shape (n_samples, n_features).")
    return X


class MissingValueImputer:
    """Replace NaNs with running feature means or a constant value."""

    def __init__(self, strategy: str = "mean", fill_value: float = 0.0) -> None:
        if strategy not in {"mean", "constant"}:
            raise ValueError("strategy must be either 'mean' or 'constant'.")
        self.strategy = strategy
        self.fill_value = float(fill_value)
        self.stats_ = RunningStats()
        self.n_features_in_: Optional[int] = None

    def partial_fit(self, X: Array, y: Optional[Array] = None) -> "MissingValueImputer":
        X = _validate_2d(X)
        self.stats_.update(X)
        self.n_features_in_ = X.shape[1]
        return self

    def fit(self, X: Array, y: Optional[Array] = None) -> "MissingValueImputer":
        self.stats_ = RunningStats()
        return self.partial_fit(X, y)

    def transform(self, X: Array) -> Array:
        X = _validate_2d(X).copy()
        self._check_fitted(X)
        fill = self.stats_.mean if self.strategy == "mean" else np.full(X.shape[1], self.fill_value)
        fill = np.where(np.isnan(fill), self.fill_value, fill)
        rows, cols = np.where(np.isnan(X))
        if rows.size:
            X[rows, cols] = fill[cols]
        return X

    def fit_transform(self, X: Array, y: Optional[Array] = None) -> Array:
        return self.fit(X, y).transform(X)

    def _check_fitted(self, X: Array) -> None:
        if self.n_features_in_ is None:
            raise RuntimeError("MissingValueImputer must be fitted before transform.")
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, received {X.shape[1]}.")


class StandardScaler:
    """Feature-wise standardisation with streaming mean and variance."""

    def __init__(self, with_mean: bool = True, with_std: bool = True) -> None:
        self.with_mean = with_mean
        self.with_std = with_std
        self.stats_ = RunningStats()
        self.imputer_ = MissingValueImputer(strategy="mean")
        self.n_features_in_: Optional[int] = None

    def partial_fit(self, X: Array, y: Optional[Array] = None) -> "StandardScaler":
        X = _validate_2d(X)
        self.stats_.update(X)
        self.imputer_.partial_fit(X)
        self.n_features_in_ = X.shape[1]
        return self

    def fit(self, X: Array, y: Optional[Array] = None) -> "StandardScaler":
        self.stats_ = RunningStats()
        self.imputer_ = MissingValueImputer(strategy="mean")
        return self.partial_fit(X, y)

    def transform(self, X: Array) -> Array:
        X = _validate_2d(X)
        self._check_fitted(X)
        X = self.imputer_.transform(X)
        if self.with_mean:
            X = X - self.stats_.mean
        if self.with_std:
            X = X / self.stats_.std
        return X

    def fit_transform(self, X: Array, y: Optional[Array] = None) -> Array:
        return self.fit(X, y).transform(X)

    def _check_fitted(self, X: Array) -> None:
        if self.n_features_in_ is None:
            raise RuntimeError("StandardScaler must be fitted before transform.")
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, received {X.shape[1]}.")


class MinMaxScaler:
    """Scale features to a fixed range using incremental min/max values."""

    def __init__(self, feature_range: tuple[float, float] = (0.0, 1.0)) -> None:
        min_value, max_value = feature_range
        if min_value >= max_value:
            raise ValueError("feature_range min must be smaller than max.")
        self.feature_range = feature_range
        self.stats_ = RunningStats()
        self.imputer_ = MissingValueImputer(strategy="mean")
        self.n_features_in_: Optional[int] = None

    def partial_fit(self, X: Array, y: Optional[Array] = None) -> "MinMaxScaler":
        X = _validate_2d(X)
        self.stats_.update(X)
        self.imputer_.partial_fit(X)
        self.n_features_in_ = X.shape[1]
        return self

    def fit(self, X: Array, y: Optional[Array] = None) -> "MinMaxScaler":
        self.stats_ = RunningStats()
        self.imputer_ = MissingValueImputer(strategy="mean")
        return self.partial_fit(X, y)

    def transform(self, X: Array) -> Array:
        X = _validate_2d(X)
        self._check_fitted(X)
        X = self.imputer_.transform(X)
        data_min = self.stats_.data_min
        data_max = self.stats_.data_max
        denom = np.where(data_max - data_min == 0, 1.0, data_max - data_min)
        scaled = (X - data_min) / denom
        low, high = self.feature_range
        return scaled * (high - low) + low

    def fit_transform(self, X: Array, y: Optional[Array] = None) -> Array:
        return self.fit(X, y).transform(X)

    def _check_fitted(self, X: Array) -> None:
        if self.n_features_in_ is None:
            raise RuntimeError("MinMaxScaler must be fitted before transform.")
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, received {X.shape[1]}.")


class OneHotEncoder:
    """Incremental one-hot encoder for integer/string categorical columns.

    Categories are expanded as new chunks arrive. Unknown values during
    transform can either be ignored or raise an error. Output columns are
    ordered by input feature, then sorted category value as string.
    """

    def __init__(self, handle_unknown: str = "ignore") -> None:
        if handle_unknown not in {"ignore", "error"}:
            raise ValueError("handle_unknown must be 'ignore' or 'error'.")
        self.handle_unknown = handle_unknown
        self.categories_: list[np.ndarray] | None = None
        self.n_features_in_: Optional[int] = None

    def partial_fit(self, X: Array, y: Optional[Array] = None) -> "OneHotEncoder":
        X = np.asarray(X, dtype=object)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.ndim != 2:
            raise ValueError("X must be a 1D or 2D array.")
        if self.categories_ is None:
            self.n_features_in_ = X.shape[1]
            self.categories_ = []
            for j in range(X.shape[1]):
                vals = X[:, j]
                vals = vals[~_is_missing_object(vals)]
                self.categories_.append(_sorted_object_unique(vals))
        else:
            if X.shape[1] != self.n_features_in_:
                raise ValueError(f"Expected {self.n_features_in_} features, received {X.shape[1]}.")
            for j in range(X.shape[1]):
                vals = X[:, j]
                vals = vals[~_is_missing_object(vals)]
                self.categories_[j] = _sorted_object_unique(np.concatenate([self.categories_[j], vals]))
        return self

    def fit(self, X: Array, y: Optional[Array] = None) -> "OneHotEncoder":
        self.categories_ = None
        self.n_features_in_ = None
        return self.partial_fit(X, y)

    def transform(self, X: Array) -> Array:
        if self.categories_ is None or self.n_features_in_ is None:
            raise RuntimeError("OneHotEncoder must be fitted before transform.")
        X = np.asarray(X, dtype=object)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.ndim != 2:
            raise ValueError("X must be a 1D or 2D array.")
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, received {X.shape[1]}.")
        blocks = []
        for j, cats in enumerate(self.categories_):
            block = np.zeros((X.shape[0], cats.size), dtype=float)
            cat_to_index = {str(cat): idx for idx, cat in enumerate(cats)}
            for i, value in enumerate(X[:, j]):
                if _is_single_missing(value):
                    continue
                key = str(value)
                if key not in cat_to_index:
                    if self.handle_unknown == "error":
                        raise ValueError(f"Unknown category {value!r} in feature {j}.")
                    continue
                block[i, cat_to_index[key]] = 1.0
            blocks.append(block)
        return np.hstack(blocks) if blocks else np.empty((X.shape[0], 0))

    def fit_transform(self, X: Array, y: Optional[Array] = None) -> Array:
        return self.fit(X, y).transform(X)


def _is_single_missing(value) -> bool:
    try:
        return bool(value is None or (isinstance(value, float) and np.isnan(value)))
    except TypeError:
        return False


def _is_missing_object(values: Array) -> Array:
    return np.array([_is_single_missing(v) for v in values], dtype=bool)


def _sorted_object_unique(values: Array) -> Array:
    if values.size == 0:
        return np.asarray([], dtype=object)
    return np.asarray(sorted({str(v) for v in values}), dtype=object)
