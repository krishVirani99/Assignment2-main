"""Metrics and streaming metric trackers."""

from __future__ import annotations

import numpy as np

Array = np.ndarray


def _validate_targets(y_true: Array, y_pred: Array) -> tuple[Array, Array]:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    if y_true.shape[0] != y_pred.shape[0]:
        raise ValueError("y_true and y_pred must have the same length.")
    if y_true.size == 0:
        raise ValueError("Targets must not be empty.")
    return y_true, y_pred


def accuracy_score(y_true: Array, y_pred: Array) -> float:
    """Classification accuracy."""
    y_true, y_pred = _validate_targets(y_true, y_pred)
    return float(np.mean(y_true == y_pred))


def precision_recall_f1(y_true: Array, y_pred: Array, average: str = "macro") -> tuple[float, float, float]:
    """Precision, recall and F1 for binary or multiclass classification.

    ``average='macro'`` computes the unweighted mean across classes.
    ``average='micro'`` computes global precision/recall/F1.
    """
    if average not in {"macro", "micro"}:
        raise ValueError("average must be either 'macro' or 'micro'.")
    y_true, y_pred = _validate_targets(y_true, y_pred)
    classes = np.union1d(np.unique(y_true), np.unique(y_pred))

    if average == "micro":
        tp = sum(np.logical_and(y_true == c, y_pred == c).sum() for c in classes)
        fp = sum(np.logical_and(y_true != c, y_pred == c).sum() for c in classes)
        fn = sum(np.logical_and(y_true == c, y_pred != c).sum() for c in classes)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        return float(precision), float(recall), float(f1)

    precisions = []
    recalls = []
    f1s = []
    for c in classes:
        tp = np.logical_and(y_true == c, y_pred == c).sum()
        fp = np.logical_and(y_true != c, y_pred == c).sum()
        fn = np.logical_and(y_true == c, y_pred != c).sum()
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
    return float(np.mean(precisions)), float(np.mean(recalls)), float(np.mean(f1s))


def mean_squared_error(y_true: Array, y_pred: Array) -> float:
    """Mean squared error."""
    y_true, y_pred = _validate_targets(y_true, y_pred)
    return float(np.mean((y_true.astype(float) - y_pred.astype(float)) ** 2))


def mean_absolute_error(y_true: Array, y_pred: Array) -> float:
    """Mean absolute error."""
    y_true, y_pred = _validate_targets(y_true, y_pred)
    return float(np.mean(np.abs(y_true.astype(float) - y_pred.astype(float))))


class StreamingClassificationMetrics:
    """Accumulate classification metrics across streaming chunks.

    Supports update/reset/result, confusion matrix accumulation, binary AUC
    accumulation when scores are provided, and optional rolling-window accuracy.
    """

    def __init__(self, classes: Array | None = None, rolling_window: int | None = None) -> None:
        self.classes_ = None if classes is None else np.asarray(classes)
        self.rolling_window = rolling_window
        self.correct_ = 0
        self.count_ = 0
        self.y_true_history_: list[Array] = []
        self.y_pred_history_: list[Array] = []
        self.y_score_history_: list[Array] = []
        self.history_: dict[str, list[float]] = {
            "accuracy": [],
            "precision": [],
            "recall": [],
            "f1": [],
            "auc": [],
            "rolling_accuracy": [],
        }

    def update(self, y_true: Array, y_pred: Array, y_score: Array | None = None) -> dict[str, float]:
        y_true, y_pred = _validate_targets(y_true, y_pred)
        if self.classes_ is None:
            self.classes_ = np.union1d(np.unique(y_true), np.unique(y_pred))
        else:
            self.classes_ = np.union1d(self.classes_, np.union1d(np.unique(y_true), np.unique(y_pred)))

        self.correct_ += int(np.sum(y_true == y_pred))
        self.count_ += int(y_true.size)
        self.y_true_history_.append(y_true.copy())
        self.y_pred_history_.append(y_pred.copy())
        if y_score is not None:
            scores = np.asarray(y_score, dtype=float).reshape(-1)
            if scores.shape[0] != y_true.shape[0]:
                raise ValueError("y_score must have the same length as y_true.")
            self.y_score_history_.append(scores.copy())

        all_true = np.concatenate(self.y_true_history_)
        all_pred = np.concatenate(self.y_pred_history_)
        precision, recall, f1 = precision_recall_f1(all_true, all_pred)
        metrics = {
            "accuracy": self.accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "auc": self.auc,
            "rolling_accuracy": self.rolling_accuracy,
        }
        for name, value in metrics.items():
            self.history_[name].append(float(value))
        return metrics

    @property
    def accuracy(self) -> float:
        return float(self.correct_ / self.count_) if self.count_ else 0.0

    @property
    def confusion_matrix(self) -> Array:
        if self.classes_ is None:
            return np.zeros((0, 0), dtype=int)
        cm = np.zeros((self.classes_.size, self.classes_.size), dtype=int)
        if not self.y_true_history_:
            return cm
        y_true = np.concatenate(self.y_true_history_)
        y_pred = np.concatenate(self.y_pred_history_)
        index = {c: i for i, c in enumerate(self.classes_)}
        for t, p in zip(y_true, y_pred):
            cm[index[t], index[p]] += 1
        return cm

    @property
    def rolling_accuracy(self) -> float:
        if not self.y_true_history_:
            return 0.0
        if self.rolling_window is None:
            return self.accuracy
        y_true = np.concatenate(self.y_true_history_)[-self.rolling_window:]
        y_pred = np.concatenate(self.y_pred_history_)[-self.rolling_window:]
        return float(np.mean(y_true == y_pred)) if y_true.size else 0.0

    @property
    def auc(self) -> float:
        if not self.y_score_history_ or self.classes_ is None or self.classes_.size != 2:
            return 0.0
        y_true = np.concatenate(self.y_true_history_)
        scores = np.concatenate(self.y_score_history_)
        positive = self.classes_[-1]
        binary_true = (y_true == positive).astype(int)
        return _binary_auc(binary_true, scores)

    def result(self) -> dict[str, float | Array]:
        return {
            "accuracy": self.accuracy,
            "rolling_accuracy": self.rolling_accuracy,
            "confusion_matrix": self.confusion_matrix,
            "auc": self.auc,
        }

    def reset(self) -> None:
        classes = None if self.classes_ is None else self.classes_.copy()
        rolling_window = self.rolling_window
        self.__init__(classes=classes, rolling_window=rolling_window)


def _binary_auc(y_true_binary: Array, scores: Array) -> float:
    y = np.asarray(y_true_binary, dtype=int).reshape(-1)
    scores = np.asarray(scores, dtype=float).reshape(-1)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.0
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, scores.size + 1, dtype=float)
    # Average tied ranks for numerical stability.
    unique_scores, inverse = np.unique(scores, return_inverse=True)
    for k in range(unique_scores.size):
        mask = inverse == k
        if mask.sum() > 1:
            ranks[mask] = ranks[mask].mean()
    rank_sum_pos = ranks[y == 1].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


class StreamingRegressionMetrics:
    """Accumulate MAE and MSE across streaming chunks."""

    def __init__(self) -> None:
        self.sum_abs_error_ = 0.0
        self.sum_squared_error_ = 0.0
        self.count_ = 0
        self.history_: dict[str, list[float]] = {"mae": [], "mse": []}

    def update(self, y_true: Array, y_pred: Array) -> dict[str, float]:
        y_true, y_pred = _validate_targets(y_true, y_pred)
        errors = y_true.astype(float) - y_pred.astype(float)
        self.sum_abs_error_ += float(np.abs(errors).sum())
        self.sum_squared_error_ += float((errors**2).sum())
        self.count_ += int(y_true.size)
        metrics = {"mae": self.mae, "mse": self.mse}
        for name, value in metrics.items():
            self.history_[name].append(float(value))
        return metrics

    @property
    def mae(self) -> float:
        return self.sum_abs_error_ / self.count_ if self.count_ else 0.0

    @property
    def mse(self) -> float:
        return self.sum_squared_error_ / self.count_ if self.count_ else 0.0

    def result(self) -> dict[str, float]:
        return {"mae": self.mae, "mse": self.mse}

    def reset(self) -> None:
        self.__init__()
