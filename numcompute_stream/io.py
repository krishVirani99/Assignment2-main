"""Input/output helpers for small NumPy-only streaming demos."""

from __future__ import annotations

from pathlib import Path
from typing import Generator, Iterable, Optional, Tuple, Union

import numpy as np

Array = np.ndarray


def _ensure_2d(data: Array) -> Array:
    """Return a 2D array even when NumPy loads a single CSV row."""
    if data.ndim == 0:
        raise ValueError("CSV file does not contain a valid table.")
    if data.ndim == 1:
        return data.reshape(1, -1)
    return data


def load_csv(
    path: Union[str, Path],
    target_column: Union[int, str] = -1,
    delimiter: str = ",",
    has_header: bool = True,
    dtype: type = float,
    return_header: bool = False,
) -> Union[Tuple[Array, Array], Tuple[Array, Array, list[str]]]:
    """Load a numeric CSV file using NumPy only.

    Parameters
    ----------
    path:
        CSV file path.
    target_column:
        Index or header name of the target column. Defaults to the last column.
    delimiter:
        CSV delimiter.
    has_header:
        Whether the first row stores column names.
    dtype:
        Numeric dtype used for features and target values.
    return_header:
        If True, return feature column names as the third return value.

    Returns
    -------
    X, y or X, y, feature_names
        Feature matrix with shape ``(n_samples, n_features)`` and target vector
        with shape ``(n_samples,)``.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"CSV file not found: {file_path}")

    header: Optional[list[str]] = None
    if has_header:
        with file_path.open("r", encoding="utf-8") as f:
            first_line = f.readline().strip()
        if not first_line:
            raise ValueError("CSV header is empty.")
        header = [name.strip() for name in first_line.split(delimiter)]

    data = np.genfromtxt(
        file_path,
        delimiter=delimiter,
        skip_header=1 if has_header else 0,
        dtype=dtype,
        invalid_raise=False,
    )
    data = _ensure_2d(np.asarray(data, dtype=float))

    if data.shape[1] < 2:
        raise ValueError("CSV must contain at least one feature column and one target column.")

    if isinstance(target_column, str):
        if header is None:
            raise ValueError("target_column can be a name only when has_header=True.")
        if target_column not in header:
            raise ValueError(f"Target column {target_column!r} not found in CSV header.")
        target_idx = header.index(target_column)
    else:
        target_idx = int(target_column)
        if target_idx < 0:
            target_idx += data.shape[1]

    if target_idx < 0 or target_idx >= data.shape[1]:
        raise IndexError("target_column is out of range.")

    y = data[:, target_idx]
    X = np.delete(data, target_idx, axis=1)

    if return_header:
        if header is None:
            feature_names = [f"x{i}" for i in range(X.shape[1])]
        else:
            feature_names = [name for i, name in enumerate(header) if i != target_idx]
        return X, y, feature_names
    return X, y


def stream_chunks(
    X: Array,
    y: Optional[Array] = None,
    chunk_size: int = 32,
    shuffle: bool = False,
    random_state: Optional[int] = None,
) -> Generator[Union[Array, Tuple[Array, Array]], None, None]:
    """Yield data in chunks to simulate streaming input."""
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError("X must be a 2D array.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    n_samples = X.shape[0]
    indices = np.arange(n_samples)
    if shuffle:
        rng = np.random.default_rng(random_state)
        rng.shuffle(indices)

    y_array = None if y is None else np.asarray(y)
    if y_array is not None and y_array.shape[0] != n_samples:
        raise ValueError("X and y must contain the same number of samples.")

    for start in range(0, n_samples, chunk_size):
        batch_idx = indices[start : start + chunk_size]
        if y_array is None:
            yield X[batch_idx]
        else:
            yield X[batch_idx], y_array[batch_idx]


def train_test_split(
    X: Array,
    y: Array,
    test_size: float = 0.2,
    shuffle: bool = True,
    random_state: Optional[int] = None,
) -> Tuple[Array, Array, Array, Array]:
    """Split arrays into train and test subsets using NumPy only."""
    X = np.asarray(X)
    y = np.asarray(y)
    if X.ndim != 2:
        raise ValueError("X must be a 2D array.")
    if y.ndim != 1:
        raise ValueError("y must be a 1D array.")
    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y must contain the same number of samples.")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    n_samples = X.shape[0]
    indices = np.arange(n_samples)
    if shuffle:
        rng = np.random.default_rng(random_state)
        rng.shuffle(indices)

    n_test = max(1, int(round(n_samples * test_size)))
    test_idx = indices[:n_test]
    train_idx = indices[n_test:]
    if train_idx.size == 0:
        raise ValueError("Not enough samples for the requested test_size.")
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]
