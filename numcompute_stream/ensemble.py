"""Tree-based ensemble models using NumPy only."""

from __future__ import annotations

import copy
from typing import Optional

import numpy as np

from .tree import DecisionTreeClassifier

Array = np.ndarray


class BaggingClassifier:
    """Bagging ensemble of decision trees.

    ``partial_fit`` stores incoming chunks and refits all trees on bootstrap
    samples of the accumulated stream buffer. This provides a clear shared API
    between a single tree and an ensemble while keeping the implementation
    understandable for coursework.
    """

    def __init__(
        self,
        base_estimator: Optional[DecisionTreeClassifier] = None,
        n_estimators: int = 5,
        max_samples: int | float = 1.0,
        bootstrap: bool = True,
        random_state: Optional[int] = None,
    ) -> None:
        if n_estimators < 1:
            raise ValueError("n_estimators must be positive.")
        self.base_estimator = base_estimator or DecisionTreeClassifier(max_depth=5)
        self.n_estimators = int(n_estimators)
        self.max_samples = max_samples
        self.bootstrap = bootstrap
        self.random_state = random_state

        self.estimators_: list[DecisionTreeClassifier] = []
        self.classes_: Optional[Array] = None
        self.n_features_in_: Optional[int] = None
        self._X_buffer: Optional[Array] = None
        self._y_buffer: Optional[Array] = None
        self._rng = np.random.default_rng(random_state)

    def fit(self, X: Array, y: Array) -> "BaggingClassifier":
        X, y = self._validate_X_y(X, y)
        self._X_buffer = X.copy()
        self._y_buffer = y.copy()
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        self._fit_estimators(X, y)
        return self

    def partial_fit(self, X: Array, y: Array, classes: Optional[Array] = None) -> "BaggingClassifier":
        X, y = self._validate_X_y(X, y)
        if self._X_buffer is None:
            self._X_buffer = X.copy()
            self._y_buffer = y.copy()
        else:
            if X.shape[1] != self._X_buffer.shape[1]:
                raise ValueError(
                    f"Expected {self._X_buffer.shape[1]} features, received {X.shape[1]}."
                )
            self._X_buffer = np.vstack([self._X_buffer, X])
            self._y_buffer = np.concatenate([self._y_buffer, y])

        if classes is not None:
            self.classes_ = np.asarray(classes)
        elif self.classes_ is None:
            self.classes_ = np.unique(self._y_buffer)
        else:
            self.classes_ = np.union1d(self.classes_, np.unique(self._y_buffer))

        self.n_features_in_ = self._X_buffer.shape[1]
        self._fit_estimators(self._X_buffer, self._y_buffer)
        return self

    def predict(self, X: Array) -> Array:
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, received {X.shape[1]}.")
        predictions = np.vstack([estimator.predict(X) for estimator in self.estimators_])
        return self._majority_vote(predictions)

    def score(self, X: Array, y: Array) -> float:
        y = np.asarray(y).reshape(-1)
        pred = self.predict(X)
        if pred.shape[0] != y.shape[0]:
            raise ValueError("X and y must contain the same number of samples.")
        return float(np.mean(pred == y))

    def _fit_estimators(self, X: Array, y: Array) -> None:
        self.estimators_ = []
        n_samples = X.shape[0]
        sample_size = self._sample_size(n_samples)
        for i in range(self.n_estimators):
            indices = self._rng.choice(n_samples, size=sample_size, replace=self.bootstrap)
            estimator = copy.deepcopy(self.base_estimator)
            estimator.random_state = None if self.random_state is None else self.random_state + i + 1
            estimator._rng = np.random.default_rng(estimator.random_state)
            estimator.fit(X[indices], y[indices])
            # Preserve full class order for stable ensemble voting.
            estimator.classes_ = self.classes_.copy()
            self.estimators_.append(estimator)

    def _sample_size(self, n_samples: int) -> int:
        if isinstance(self.max_samples, float):
            if not 0 < self.max_samples <= 1:
                raise ValueError("float max_samples must be in (0, 1].")
            return max(1, int(round(n_samples * self.max_samples)))
        sample_size = int(self.max_samples)
        if sample_size < 1 or sample_size > n_samples:
            raise ValueError("integer max_samples must be between 1 and n_samples.")
        return sample_size

    def _majority_vote(self, predictions: Array) -> Array:
        voted = []
        for column in predictions.T:
            counts = np.array([(column == c).sum() for c in self.classes_])
            voted.append(self.classes_[int(np.argmax(counts))])
        return np.asarray(voted)

    def _validate_X_y(self, X: Array, y: Array) -> tuple[Array, Array]:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).reshape(-1)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")
        if y.ndim != 1:
            raise ValueError("y must be a 1D array.")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must contain the same number of samples.")
        if X.shape[0] == 0:
            raise ValueError("Training data must not be empty.")
        return X, y

    def _check_fitted(self) -> None:
        if not self.estimators_ or self.classes_ is None or self.n_features_in_ is None:
            raise RuntimeError("BaggingClassifier is not fitted yet.")


class RandomForestClassifier(BaggingClassifier):
    """Random forest variant using feature subsampling inside each tree."""

    def __init__(
        self,
        n_estimators: int = 7,
        max_depth: int = 6,
        max_features: int | float | str = "sqrt",
        max_samples: int | float = 1.0,
        bootstrap: bool = True,
        random_state: Optional[int] = None,
    ) -> None:
        tree = DecisionTreeClassifier(
            max_depth=max_depth,
            max_features=max_features,
            random_state=random_state,
        )
        super().__init__(
            base_estimator=tree,
            n_estimators=n_estimators,
            max_samples=max_samples,
            bootstrap=bootstrap,
            random_state=random_state,
        )


class EnsembleClassifier(BaggingClassifier):
    """Spec-compatible ensemble manager for multiple decision trees.

    The default method is bagging. This class exposes the same streaming
    partial_fit/predict interface as the base tree model.
    """

    def __init__(
        self,
        n_estimators: int = 5,
        method: str = "bagging",
        max_depth: int = 5,
        max_features: int | float | str | None = None,
        random_state: Optional[int] = None,
    ) -> None:
        if method not in {"bagging", "random_forest"}:
            raise ValueError("method must be 'bagging' or 'random_forest'.")
        tree_features = "sqrt" if method == "random_forest" and max_features is None else max_features
        base = DecisionTreeClassifier(max_depth=max_depth, max_features=tree_features, random_state=random_state)
        super().__init__(base_estimator=base, n_estimators=n_estimators, random_state=random_state)
        self.method = method
