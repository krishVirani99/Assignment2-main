"""Stream trainer for chunk-wise model fitting, scoring and logging."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .metrics import StreamingClassificationMetrics, accuracy_score

Array = np.ndarray


class StreamTrainer:
    """Manage model/pipeline training and per-chunk logs in streaming settings."""

    def __init__(self, model: Any, metric_tracker: Optional[Any] = None) -> None:
        self.model = model
        self.metric_tracker = metric_tracker or StreamingClassificationMetrics()
        self.logs_: list[dict[str, float]] = []
        self.chunk_index_ = 0

    def fit_chunk(self, X: Array, y: Array, classes: Optional[Array] = None) -> dict[str, float]:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).reshape(-1)
        if hasattr(self.model, "partial_fit"):
            self.model.partial_fit(X, y, classes=classes)
        else:
            self.model.fit(X, y)
        return self.score_chunk(X, y)

    def score_chunk(self, X: Array, y: Array) -> dict[str, float]:
        y = np.asarray(y).reshape(-1)
        y_pred = self.model.predict(X)
        metrics = self.metric_tracker.update(y, y_pred)
        self.chunk_index_ += 1
        log = {
            "chunk": float(self.chunk_index_),
            "chunk_accuracy": accuracy_score(y, y_pred),
            "cumulative_accuracy": float(metrics.get("accuracy", 0.0)),
            "memory_bytes": float(self._memory_footprint()),
        }
        for key, value in metrics.items():
            if isinstance(value, (int, float, np.floating)):
                log[key] = float(value)
        self.logs_.append(log)
        return log

    def reset_logs(self) -> None:
        self.logs_.clear()
        self.chunk_index_ = 0
        if hasattr(self.metric_tracker, "reset"):
            self.metric_tracker.reset()

    def _memory_footprint(self) -> int:
        total = 0
        for name in ("_X_buffer", "_y_buffer"):
            value = getattr(self.model, name, None)
            if isinstance(value, np.ndarray):
                total += int(value.nbytes)
        estimators = getattr(self.model, "estimators_", [])
        for estimator in estimators:
            for name in ("_X_buffer", "_y_buffer"):
                value = getattr(estimator, name, None)
                if isinstance(value, np.ndarray):
                    total += int(value.nbytes)
        return total
