"""Simple benchmark: loop-based vs vectorised metric/statistic computation.

Run from the project root:
    python benchmark/benchmark_vectorised.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from numcompute_stream.metrics import accuracy_score  # noqa: E402


def loop_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    correct = 0
    for true_value, pred_value in zip(y_true, y_pred):
        if true_value == pred_value:
            correct += 1
    return correct / len(y_true)


def vectorised_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return accuracy_score(y_true, y_pred)


def loop_feature_mean(X: np.ndarray) -> np.ndarray:
    means = []
    for col in range(X.shape[1]):
        total = 0.0
        count = 0
        for row in range(X.shape[0]):
            value = X[row, col]
            if not np.isnan(value):
                total += value
                count += 1
        means.append(total / count if count else 0.0)
    return np.array(means)


def vectorised_feature_mean(X: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        means = np.nanmean(X, axis=0)
    return np.where(np.isnan(means), 0.0, means)


def time_call(function, *args, repeats: int = 5):
    start = time.perf_counter()
    result = None
    for _ in range(repeats):
        result = function(*args)
    elapsed = time.perf_counter() - start
    return elapsed / repeats, result


def main() -> None:
    rng = np.random.default_rng(123)
    n_samples = 100_000
    n_features = 20
    X = rng.normal(size=(n_samples, n_features))
    X[rng.random(X.shape) < 0.01] = np.nan
    y_true = rng.integers(0, 2, size=n_samples)
    y_pred = rng.integers(0, 2, size=n_samples)

    loop_acc_time, loop_acc = time_call(loop_accuracy, y_true, y_pred)
    vec_acc_time, vec_acc = time_call(vectorised_accuracy, y_true, y_pred)
    loop_mean_time, loop_mean = time_call(loop_feature_mean, X, repeats=2)
    vec_mean_time, vec_mean = time_call(vectorised_feature_mean, X, repeats=2)

    lines = [
        "Benchmark: loop vs vectorised NumPy",
        "===================================",
        f"Samples: {n_samples}",
        f"Features: {n_features}",
        "",
        f"Loop accuracy time:       {loop_acc_time:.6f} sec | value={loop_acc:.4f}",
        f"Vectorised accuracy time: {vec_acc_time:.6f} sec | value={vec_acc:.4f}",
        f"Accuracy speed-up:        {loop_acc_time / vec_acc_time:.2f}x",
        "",
        f"Loop mean time:           {loop_mean_time:.6f} sec",
        f"Vectorised mean time:     {vec_mean_time:.6f} sec",
        f"Mean speed-up:            {loop_mean_time / vec_mean_time:.2f}x",
        f"Mean values close:        {np.allclose(loop_mean, vec_mean)}",
    ]
    text = "\n".join(lines)
    print(text)
    output_path = Path(__file__).with_name("benchmark_results.txt")
    output_path.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
