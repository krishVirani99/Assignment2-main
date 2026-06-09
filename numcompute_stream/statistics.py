"""Incremental statistics with NaN-safe updates."""

from __future__ import annotations

from typing import Optional
import warnings

import numpy as np

Array = np.ndarray


def safe_nanmean(X: Array, axis: int = 0, default: float = 0.0) -> Array:
    """NaN-safe mean that replaces all-NaN outputs with ``default``."""
    X = np.asarray(X, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        with np.errstate(all="ignore"):
            result = np.nanmean(X, axis=axis)
    return np.where(np.isnan(result), default, result)


def safe_nanstd(X: Array, axis: int = 0, default: float = 1.0) -> Array:
    """NaN-safe standard deviation with safe replacement for zero/NaN std."""
    X = np.asarray(X, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        with np.errstate(all="ignore"):
            result = np.nanstd(X, axis=axis)
    result = np.where(np.isnan(result), default, result)
    return np.where(result == 0, default, result)


class RunningStats:
    """Track feature-wise mean, variance, min and max under chunk-wise updates.

    NaN values are ignored for mean/variance/min/max. Features containing only
    NaNs remain stable by using safe defaults.
    """

    def __init__(self) -> None:
        self.count_: Optional[Array] = None
        self.mean_: Optional[Array] = None
        self.m2_: Optional[Array] = None
        self.min_: Optional[Array] = None
        self.max_: Optional[Array] = None
        self.n_features_in_: Optional[int] = None

    def update(self, X: Array) -> "RunningStats":
        """Update statistics with a new chunk of data."""
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.ndim != 2:
            raise ValueError("X must be a 1D or 2D numeric array.")
        if X.shape[0] == 0:
            return self

        if self.n_features_in_ is None:
            self.n_features_in_ = X.shape[1]
            self.count_ = np.zeros(X.shape[1], dtype=float)
            self.mean_ = np.zeros(X.shape[1], dtype=float)
            self.m2_ = np.zeros(X.shape[1], dtype=float)
            self.min_ = np.full(X.shape[1], np.inf, dtype=float)
            self.max_ = np.full(X.shape[1], -np.inf, dtype=float)
        elif X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, received {X.shape[1]}."
            )

        valid = ~np.isnan(X)
        chunk_count = valid.sum(axis=0).astype(float)
        if np.all(chunk_count == 0):
            return self

        filled = np.where(valid, X, 0.0)
        chunk_sum = filled.sum(axis=0)
        chunk_mean = np.divide(
            chunk_sum,
            chunk_count,
            out=np.zeros_like(chunk_sum, dtype=float),
            where=chunk_count > 0,
        )
        centered = np.where(valid, X - chunk_mean, 0.0)
        chunk_m2 = (centered**2).sum(axis=0)

        old_count = self.count_.copy()
        new_count = old_count + chunk_count
        delta = chunk_mean - self.mean_

        update_mask = chunk_count > 0
        self.mean_ = np.where(
            update_mask,
            self.mean_ + delta * np.divide(
                chunk_count,
                new_count,
                out=np.zeros_like(chunk_count, dtype=float),
                where=new_count > 0,
            ),
            self.mean_,
        )
        correction = np.divide(
            old_count * chunk_count,
            new_count,
            out=np.zeros_like(new_count, dtype=float),
            where=new_count > 0,
        ) * delta**2
        self.m2_ = np.where(update_mask, self.m2_ + chunk_m2 + correction, self.m2_)
        self.count_ = new_count

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            with np.errstate(all="ignore"):
                chunk_min = np.nanmin(X, axis=0)
                chunk_max = np.nanmax(X, axis=0)
        chunk_min = np.where(np.isnan(chunk_min), np.inf, chunk_min)
        chunk_max = np.where(np.isnan(chunk_max), -np.inf, chunk_max)
        self.min_ = np.minimum(self.min_, chunk_min)
        self.max_ = np.maximum(self.max_, chunk_max)
        return self

    @property
    def mean(self) -> Array:
        self._check_fitted()
        return self.mean_.copy()

    @property
    def variance(self) -> Array:
        self._check_fitted()
        return np.divide(
            self.m2_,
            self.count_,
            out=np.zeros_like(self.m2_, dtype=float),
            where=self.count_ > 0,
        )

    @property
    def std(self) -> Array:
        std = np.sqrt(self.variance)
        return np.where(std == 0, 1.0, std)

    @property
    def data_min(self) -> Array:
        self._check_fitted()
        return np.where(np.isinf(self.min_), 0.0, self.min_).copy()

    @property
    def data_max(self) -> Array:
        self._check_fitted()
        return np.where(np.isinf(self.max_), 0.0, self.max_).copy()

    def reset(self) -> None:
        """Clear all tracked statistics."""
        self.__init__()

    def _check_fitted(self) -> None:
        if self.count_ is None or self.mean_ is None or self.m2_ is None:
            raise RuntimeError("RunningStats has not been updated yet.")


def class_counts(y: Array, classes: Optional[Array] = None) -> tuple[Array, Array]:
    """Return sorted classes and their counts."""
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError("y must be a 1D array.")
    if classes is None:
        classes = np.unique(y)
    classes = np.asarray(classes)
    counts = np.array([(y == c).sum() for c in classes], dtype=int)
    return classes, counts
