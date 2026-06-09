"""Decision tree classifier implemented from scratch with NumPy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

Array = np.ndarray


@dataclass
class _TreeNode:
    prediction: float
    class_counts: Array
    feature_index: Optional[int] = None
    threshold: Optional[float] = None
    left: Optional["_TreeNode"] = None
    right: Optional["_TreeNode"] = None
    nan_go_left: bool = True

    @property
    def is_leaf(self) -> bool:
        return self.feature_index is None or self.left is None or self.right is None


class DecisionTreeClassifier:
    """A small CART-style decision tree classifier.

    The implementation supports ``partial_fit`` for streaming coursework use by
    storing observed chunks and refitting the tree after every update. This keeps
    the public API stream-compatible while preserving deterministic tree logic.
    """

    def __init__(
        self,
        max_depth: int = 5,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: Optional[int | float | str] = None,
        max_thresholds: int = 32,
        criterion: str = "gini",
        random_state: Optional[int] = None,
    ) -> None:
        if max_depth < 0:
            raise ValueError("max_depth must be non-negative.")
        if min_samples_split < 2:
            raise ValueError("min_samples_split must be at least 2.")
        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be at least 1.")
        if max_thresholds < 1:
            raise ValueError("max_thresholds must be positive.")
        if criterion not in {"gini", "entropy"}:
            raise ValueError("criterion must be either 'gini' or 'entropy'.")
        self.max_depth = int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.max_thresholds = int(max_thresholds)
        self.criterion = criterion
        self.random_state = random_state

        self.root_: Optional[_TreeNode] = None
        self.classes_: Optional[Array] = None
        self.n_features_in_: Optional[int] = None
        self.feature_means_: Optional[Array] = None
        self._X_buffer: Optional[Array] = None
        self._y_buffer: Optional[Array] = None
        self._rng = np.random.default_rng(random_state)

    def fit(self, X: Array, y: Array) -> "DecisionTreeClassifier":
        """Fit the tree on a full data array."""
        X, y = self._validate_X_y(X, y)
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        self.feature_means_ = self._feature_means(X)
        X_clean = self._replace_nan(X)
        self.root_ = self._build_tree(X_clean, y, depth=0)
        self._X_buffer = X.copy()
        self._y_buffer = y.copy()
        return self

    def partial_fit(self, X: Array, y: Array, classes: Optional[Array] = None) -> "DecisionTreeClassifier":
        """Update the tree using a new chunk.

        Parameters
        ----------
        X, y:
            New stream chunk.
        classes:
            Optional class list for the first chunk. If supplied, it is used to
            keep class ordering stable even if early chunks miss some classes.
        """
        X, y = self._validate_X_y(X, y)
        if self._X_buffer is None:
            self._X_buffer = X.copy()
            self._y_buffer = y.copy()
            if classes is not None:
                self.classes_ = np.asarray(classes)
        else:
            if X.shape[1] != self._X_buffer.shape[1]:
                raise ValueError(
                    f"Expected {self._X_buffer.shape[1]} features, received {X.shape[1]}."
                )
            self._X_buffer = np.vstack([self._X_buffer, X])
            self._y_buffer = np.concatenate([self._y_buffer, y])

        if classes is None and self.classes_ is None:
            self.classes_ = np.unique(self._y_buffer)
        elif classes is not None:
            self.classes_ = np.asarray(classes)
        else:
            self.classes_ = np.union1d(self.classes_, np.unique(self._y_buffer))

        self.n_features_in_ = self._X_buffer.shape[1]
        self.feature_means_ = self._feature_means(self._X_buffer)
        X_clean = self._replace_nan(self._X_buffer)
        self.root_ = self._build_tree(X_clean, self._y_buffer, depth=0)
        return self

    def predict(self, X: Array) -> Array:
        """Predict labels for samples."""
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, received {X.shape[1]}.")
        X_clean = self._replace_nan(X)
        return np.array([self._predict_row(row, self.root_) for row in X_clean])

    def score(self, X: Array, y: Array) -> float:
        """Return accuracy on the supplied data."""
        y = np.asarray(y).reshape(-1)
        pred = self.predict(X)
        if pred.shape[0] != y.shape[0]:
            raise ValueError("X and y must contain the same number of samples.")
        return float(np.mean(pred == y))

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

    def _feature_means(self, X: Array) -> Array:
        with np.errstate(all="ignore"):
            means = np.nanmean(X, axis=0)
        return np.where(np.isnan(means), 0.0, means)

    def _replace_nan(self, X: Array) -> Array:
        X = np.asarray(X, dtype=float).copy()
        if self.feature_means_ is None:
            means = self._feature_means(X)
        else:
            means = self.feature_means_
        rows, cols = np.where(np.isnan(X))
        if rows.size:
            X[rows, cols] = means[cols]
        return X

    def _majority_class(self, y: Array) -> tuple[float, Array]:
        counts = np.array([(y == c).sum() for c in self.classes_], dtype=int)
        # np.argmax returns the first maximum, giving deterministic tie-breaking
        # based on sorted class order.
        return self.classes_[int(np.argmax(counts))], counts

    def _gini(self, y: Array) -> float:
        if y.size == 0:
            return 0.0
        counts = np.array([(y == c).sum() for c in self.classes_], dtype=float)
        probs = counts / y.size
        return float(1.0 - np.sum(probs**2))

    def _entropy(self, y: Array) -> float:
        if y.size == 0:
            return 0.0
        counts = np.array([(y == c).sum() for c in self.classes_], dtype=float)
        probs = counts[counts > 0] / y.size
        return float(-np.sum(probs * np.log2(probs)))

    def _impurity(self, y: Array) -> float:
        return self._gini(y) if self.criterion == "gini" else self._entropy(y)

    def _build_tree(self, X: Array, y: Array, depth: int) -> _TreeNode:
        prediction, counts = self._majority_class(y)
        node = _TreeNode(prediction=prediction, class_counts=counts)

        if (
            depth >= self.max_depth
            or y.size < self.min_samples_split
            or np.unique(y).size == 1
        ):
            return node

        split = self._best_split(X, y)
        if split is None:
            return node

        feature_idx, threshold, left_mask, right_mask = split
        if left_mask.sum() < self.min_samples_leaf or right_mask.sum() < self.min_samples_leaf:
            return node

        node.feature_index = feature_idx
        node.threshold = float(threshold)
        node.nan_go_left = bool(left_mask.sum() >= right_mask.sum())
        node.left = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        node.right = self._build_tree(X[right_mask], y[right_mask], depth + 1)
        return node

    def _feature_subset(self, n_features: int) -> Array:
        if self.max_features is None:
            return np.arange(n_features)
        if isinstance(self.max_features, str):
            if self.max_features == "sqrt":
                size = max(1, int(np.sqrt(n_features)))
            elif self.max_features == "log2":
                size = max(1, int(np.log2(n_features)))
            else:
                raise ValueError("max_features string must be 'sqrt' or 'log2'.")
        elif isinstance(self.max_features, float):
            if not 0 < self.max_features <= 1:
                raise ValueError("float max_features must be in (0, 1].")
            size = max(1, int(np.ceil(self.max_features * n_features)))
        else:
            size = int(self.max_features)
            if size < 1 or size > n_features:
                raise ValueError("integer max_features must be between 1 and n_features.")
        return np.sort(self._rng.choice(n_features, size=size, replace=False))

    def _candidate_thresholds(self, values: Array) -> Array:
        unique_values = np.unique(values)
        if unique_values.size <= 1:
            return np.array([])
        thresholds = (unique_values[:-1] + unique_values[1:]) / 2.0
        if thresholds.size > self.max_thresholds:
            quantiles = np.linspace(0.0, 1.0, self.max_thresholds + 2)[1:-1]
            thresholds = np.quantile(thresholds, quantiles)
            thresholds = np.unique(thresholds)
        return thresholds

    def _best_split(self, X: Array, y: Array) -> Optional[tuple[int, float, Array, Array]]:
        parent_impurity = self._impurity(y)
        best_gain = 0.0
        best_feature = None
        best_threshold = None
        best_left = None
        best_right = None
        eps = 1e-12

        for feature_idx in self._feature_subset(X.shape[1]):
            values = X[:, feature_idx]
            thresholds = self._candidate_thresholds(values)
            for threshold in thresholds:
                left_mask = values <= threshold
                right_mask = ~left_mask
                n_left = int(left_mask.sum())
                n_right = int(right_mask.sum())
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue
                weighted_impurity = (
                    n_left * self._impurity(y[left_mask]) + n_right * self._impurity(y[right_mask])
                ) / y.size
                gain = parent_impurity - weighted_impurity
                better = gain > best_gain + eps
                tied_but_stable = (
                    abs(gain - best_gain) <= eps
                    and best_feature is not None
                    and (feature_idx < best_feature or (feature_idx == best_feature and threshold < best_threshold))
                )
                if better or tied_but_stable:
                    best_gain = gain
                    best_feature = int(feature_idx)
                    best_threshold = float(threshold)
                    best_left = left_mask
                    best_right = right_mask

        if best_feature is None or best_gain <= eps:
            return None
        return best_feature, best_threshold, best_left, best_right

    def _predict_row(self, row: Array, node: _TreeNode) -> float:
        current = node
        while not current.is_leaf:
            value = row[current.feature_index]
            if np.isnan(value):
                current = current.left if current.nan_go_left else current.right
            elif value <= current.threshold:
                current = current.left
            else:
                current = current.right
        return current.prediction

    def _check_fitted(self) -> None:
        if self.root_ is None or self.classes_ is None or self.n_features_in_ is None:
            raise RuntimeError("DecisionTreeClassifier is not fitted yet.")
