"""Streaming statistical utilities required by Assignment 2.2 specs."""

from __future__ import annotations

from collections import deque
from typing import Optional, Sequence

import numpy as np

from .statistics import RunningStats, safe_nanmean, safe_nanstd

Array = np.ndarray


def streaming_mean(X: Array, axis: int = 0) -> Array:
    """Chunk-safe NaN-aware mean."""
    return safe_nanmean(X, axis=axis)


def streaming_variance(X: Array, axis: int = 0) -> Array:
    """Chunk-safe NaN-aware variance."""
    X = np.asarray(X, dtype=float)
    with np.errstate(all="ignore"):
        var = np.nanvar(X, axis=axis)
    return np.where(np.isnan(var), 0.0, var)


def streaming_quantiles(X: Array, q: Sequence[float] = (0.25, 0.5, 0.75), axis: int = 0) -> Array:
    """NaN-aware quantiles for a chunk or accumulated buffer."""
    X = np.asarray(X, dtype=float)
    if X.size == 0:
        raise ValueError("X must not be empty.")
    with np.errstate(all="ignore"):
        return np.nanquantile(X, q, axis=axis)


def streaming_histogram(X: Array, bins: int | Sequence[float] = 10, range: Optional[tuple[float, float]] = None) -> tuple[Array, Array]:
    """Flattened NaN-safe histogram for a chunk or accumulated buffer."""
    X = np.asarray(X, dtype=float).reshape(-1)
    X = X[~np.isnan(X)]
    if X.size == 0:
        return np.zeros(int(bins) if isinstance(bins, int) else len(bins) - 1, dtype=int), np.asarray([])
    return np.histogram(X, bins=bins, range=range)


class StreamingStats:
    """Maintain running statistics and optional sliding-window summaries."""

    def __init__(self, window_size: Optional[int] = None) -> None:
        self.running = RunningStats()
        self.window_size = window_size
        self._chunks: deque[Array] = deque()
        self.n_chunks_ = 0

    def update_stats(self, X_chunk: Array) -> dict[str, Array]:
        X = np.asarray(X_chunk, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.ndim != 2:
            raise ValueError("X_chunk must be 1D or 2D.")
        self.running.update(X)
        self._chunks.append(X.copy())
        self.n_chunks_ += 1
        if self.window_size is not None:
            while len(self._chunks) > self.window_size:
                self._chunks.popleft()
        return self.result()

    def result(self) -> dict[str, Array]:
        self.running._check_fitted()
        return {
            "mean": self.running.mean,
            "variance": self.running.variance,
            "std": self.running.std,
            "min": self.running.data_min,
            "max": self.running.data_max,
        }

    def quantiles(self, q: Sequence[float] = (0.25, 0.5, 0.75), rolling: bool = False) -> Array:
        data = self._stack_chunks(rolling=rolling)
        return streaming_quantiles(data, q=q, axis=0)

    def histogram(self, bins: int | Sequence[float] = 10, rolling: bool = False) -> tuple[Array, Array]:
        data = self._stack_chunks(rolling=rolling)
        return streaming_histogram(data, bins=bins)

    def reset(self) -> None:
        self.__init__(window_size=self.window_size)

    def _stack_chunks(self, rolling: bool = False) -> Array:
        if not self._chunks:
            raise RuntimeError("No chunks have been observed yet.")
        chunks = list(self._chunks) if rolling else list(self._chunks)
        return np.vstack(chunks)
