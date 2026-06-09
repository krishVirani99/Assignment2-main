"""Composable streaming pipeline."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .metrics import StreamingClassificationMetrics, accuracy_score
from .preprocessing import StandardScaler
from .tree import DecisionTreeClassifier

Array = np.ndarray


class StreamingPipeline:
    """Connect preprocessing, model and metrics under one streaming interface."""

    def __init__(
        self,
        preprocessor: Optional[Any] = None,
        model: Optional[Any] = None,
        metric_tracker: Optional[Any] = None,
    ) -> None:
        self.preprocessor = preprocessor or StandardScaler()
        self.model = model or DecisionTreeClassifier()
        self.metric_tracker = metric_tracker or StreamingClassificationMetrics()
        self.is_fitted_ = False
        self.history_: list[dict[str, float]] = []

    def partial_fit(self, X: Array, y: Array, classes: Optional[Array] = None) -> "StreamingPipeline":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).reshape(-1)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must contain the same number of samples.")

        if hasattr(self.preprocessor, "partial_fit"):
            self.preprocessor.partial_fit(X, y)
            X_transformed = self.preprocessor.transform(X)
        elif hasattr(self.preprocessor, "fit_transform") and not self.is_fitted_:
            X_transformed = self.preprocessor.fit_transform(X, y)
        elif hasattr(self.preprocessor, "transform"):
            X_transformed = self.preprocessor.transform(X)
        else:
            X_transformed = X

        if hasattr(self.model, "partial_fit"):
            self.model.partial_fit(X_transformed, y, classes=classes)
        else:
            self.model.fit(X_transformed, y)
        self.is_fitted_ = True
        return self

    def fit(self, X: Array, y: Array) -> "StreamingPipeline":
        if hasattr(self.preprocessor, "fit_transform"):
            X_transformed = self.preprocessor.fit_transform(X, y)
        else:
            X_transformed = X
        self.model.fit(X_transformed, y)
        self.is_fitted_ = True
        return self

    def predict(self, X: Array) -> Array:
        if not self.is_fitted_:
            raise RuntimeError("StreamingPipeline is not fitted yet.")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")
        X_transformed = self.preprocessor.transform(X) if hasattr(self.preprocessor, "transform") else X
        return self.model.predict(X_transformed)

    def update_metrics(self, X: Array, y: Array) -> dict[str, float]:
        predictions = self.predict(X)
        metrics = self.metric_tracker.update(y, predictions)
        self.history_.append(metrics)
        return metrics

    def score(self, X: Array, y: Array) -> float:
        return accuracy_score(np.asarray(y).reshape(-1), self.predict(X))


class Pipeline:
    """Spec-compatible chained pipeline using (name, step) tuples.

    All transformer steps may implement partial_fit/fit and transform; the last
    step is treated as the model and may implement partial_fit/predict.
    """

    def __init__(self, steps: list[tuple[str, Any]]) -> None:
        if not steps:
            raise ValueError("steps must not be empty.")
        self.steps = steps
        self.named_steps = {name: step for name, step in steps}
        self.is_fitted_ = False

    def partial_fit(self, X: Array, y: Array | None = None, classes: Optional[Array] = None) -> "Pipeline":
        X_current = np.asarray(X, dtype=float)
        for name, step in self.steps[:-1]:
            if hasattr(step, "partial_fit"):
                step.partial_fit(X_current, y)
            elif hasattr(step, "fit") and not self.is_fitted_:
                step.fit(X_current, y)
            if hasattr(step, "transform"):
                X_current = step.transform(X_current)
        model = self.steps[-1][1]
        if y is None:
            raise ValueError("y is required when fitting the model step.")
        if hasattr(model, "partial_fit"):
            model.partial_fit(X_current, y, classes=classes)
        else:
            model.fit(X_current, y)
        self.is_fitted_ = True
        return self

    def predict(self, X: Array) -> Array:
        if not self.is_fitted_:
            raise RuntimeError("Pipeline is not fitted yet.")
        X_current = np.asarray(X, dtype=float)
        for name, step in self.steps[:-1]:
            if hasattr(step, "transform"):
                X_current = step.transform(X_current)
        return self.steps[-1][1].predict(X_current)

    def score(self, X: Array, y: Array) -> float:
        return accuracy_score(np.asarray(y).reshape(-1), self.predict(X))
