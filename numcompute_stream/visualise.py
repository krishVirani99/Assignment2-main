"""Built-in visualisation helpers based on matplotlib only."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np


def _save_if_requested(fig, save_path: str | None):
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
    return fig


def plot_metric_history(
    values: Sequence[float],
    metric_name: str = "accuracy",
    title: str | None = None,
    save_path: str | None = None,
):
    """Plot one metric over streaming chunks."""
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(1, len(values) + 1)
    ax.plot(x, values, marker="o")
    ax.set_xlabel("Chunk")
    ax.set_ylabel(metric_name)
    ax.set_title(title or f"Streaming {metric_name} over chunks")
    ax.grid(True, alpha=0.3)
    return _save_if_requested(fig, save_path)


def plot_model_comparison(
    histories: Mapping[str, Sequence[float]],
    metric_name: str = "accuracy",
    title: str | None = None,
    save_path: str | None = None,
):
    """Compare several model metric histories on one plot."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for model_name, values in histories.items():
        x = np.arange(1, len(values) + 1)
        ax.plot(x, values, marker="o", label=model_name)
    ax.set_xlabel("Chunk")
    ax.set_ylabel(metric_name)
    ax.set_title(title or f"Model comparison by {metric_name}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    return _save_if_requested(fig, save_path)


def plot_benchmark(
    labels: Sequence[str],
    times: Sequence[float],
    title: str = "Benchmark results",
    save_path: str | None = None,
):
    """Plot benchmark timings as a bar chart."""
    if len(labels) != len(times):
        raise ValueError("labels and times must have the same length.")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, times)
    ax.set_ylabel("Seconds")
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    return _save_if_requested(fig, save_path)


def plot_metric_over_time(metric_values, title="Metric over time", ylabel="metric", save_path: str | None = None, show: bool = False):
    """Required API: plot a metric such as accuracy across stream chunks."""
    fig = plot_metric_history(metric_values, metric_name=ylabel, title=title, save_path=save_path)
    if show:
        plt.show()
    return fig


def compare_models(metric1, metric2, labels=("Model 1", "Model 2"), save_path: str | None = None, show: bool = False):
    """Required API: compare two models on streaming metric values."""
    if len(labels) != 2:
        raise ValueError("labels must contain exactly two model names.")
    fig = plot_model_comparison({labels[0]: metric1, labels[1]: metric2}, save_path=save_path)
    if show:
        plt.show()
    return fig


def plot_predictions_vs_ground_truth(y_true, y_pred, save_path: str | None = None, show: bool = False):
    """Required API: visualise predictions against ground-truth labels."""
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    if y_true.shape[0] != y_pred.shape[0]:
        raise ValueError("y_true and y_pred must have the same length.")
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(1, y_true.size + 1)
    ax.plot(x, y_true, marker="o", label="Ground truth")
    ax.plot(x, y_pred, marker="x", label="Prediction")
    ax.set_xlabel("Sample")
    ax.set_ylabel("Class")
    ax.set_title("Predictions vs ground truth")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig = _save_if_requested(fig, save_path)
    if show:
        plt.show()
    return fig
