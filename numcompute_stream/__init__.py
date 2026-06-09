"""NumCompute-Stream: streaming tree-based machine learning with NumPy.

This package is intentionally lightweight for coursework use. It avoids
external ML/data libraries and exposes a small, consistent API built around
``fit``, ``partial_fit``, ``predict`` and ``update`` methods.
"""

from .io import load_csv, stream_chunks, train_test_split
from .preprocessing import MissingValueImputer, StandardScaler, MinMaxScaler, OneHotEncoder
from .statistics import RunningStats
from .stats import StreamingStats, streaming_mean, streaming_variance, streaming_quantiles, streaming_histogram
from .metrics import (
    accuracy_score,
    precision_recall_f1,
    mean_absolute_error,
    mean_squared_error,
    StreamingClassificationMetrics,
    StreamingRegressionMetrics,
)
from .tree import DecisionTreeClassifier
from .ensemble import BaggingClassifier, RandomForestClassifier, EnsembleClassifier
from .pipeline import StreamingPipeline, Pipeline
from .stream import StreamTrainer

__all__ = [
    "load_csv",
    "stream_chunks",
    "train_test_split",
    "MissingValueImputer",
    "StandardScaler",
    "MinMaxScaler",
    "OneHotEncoder",
    "RunningStats",
    "StreamingStats",
    "streaming_mean",
    "streaming_variance",
    "streaming_quantiles",
    "streaming_histogram",
    "accuracy_score",
    "precision_recall_f1",
    "mean_absolute_error",
    "mean_squared_error",
    "StreamingClassificationMetrics",
    "StreamingRegressionMetrics",
    "DecisionTreeClassifier",
    "BaggingClassifier",
    "RandomForestClassifier",
    "EnsembleClassifier",
    "StreamingPipeline",
    "Pipeline",
    "StreamTrainer",
]

__version__ = "1.0.0"
