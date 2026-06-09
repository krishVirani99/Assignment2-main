import numpy as np

from numcompute_stream.tree import DecisionTreeClassifier
from numcompute_stream.ensemble import EnsembleClassifier
from numcompute_stream.pipeline import Pipeline
from numcompute_stream.preprocessing import OneHotEncoder, StandardScaler
from numcompute_stream.stats import StreamingStats
from numcompute_stream.metrics import StreamingClassificationMetrics
from numcompute_stream.stream import StreamTrainer
from numcompute_stream.visualise import (
    plot_metric_over_time,
    compare_models,
    plot_predictions_vs_ground_truth,
)


def test_tree_entropy_criterion_partial_fit():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    clf = DecisionTreeClassifier(max_depth=2, criterion="entropy")
    clf.partial_fit(X[:2], y[:2], classes=np.array([0, 1]))
    clf.partial_fit(X[2:], y[2:])
    assert clf.predict(X).shape == (4,)


def test_ensemble_classifier_partial_fit_predict():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    clf = EnsembleClassifier(n_estimators=3, random_state=1)
    clf.partial_fit(X[:2], y[:2], classes=np.array([0, 1]))
    clf.partial_fit(X[2:], y[2:])
    assert clf.predict(X).shape == (4,)


def test_one_hot_encoder_expands_categories_incrementally():
    enc = OneHotEncoder()
    enc.partial_fit(np.array([["red"], ["blue"]], dtype=object))
    first_width = enc.transform(np.array([["red"]], dtype=object)).shape[1]
    enc.partial_fit(np.array([["green"]], dtype=object))
    second_width = enc.transform(np.array([["green"]], dtype=object)).shape[1]
    assert second_width > first_width


def test_streaming_stats_update_quantile_histogram():
    stats = StreamingStats(window_size=2)
    out = stats.update_stats(np.array([[1.0, 2.0], [3.0, 4.0]]))
    assert "mean" in out and out["mean"].shape == (2,)
    assert stats.quantiles().shape[1] == 2
    counts, edges = stats.histogram(bins=3)
    assert counts.sum() == 4


def test_metrics_result_confusion_auc_rolling():
    m = StreamingClassificationMetrics(classes=np.array([0, 1]), rolling_window=3)
    m.update(np.array([0, 1, 1]), np.array([0, 1, 0]), y_score=np.array([0.1, 0.9, 0.4]))
    result = m.result()
    assert result["confusion_matrix"].shape == (2, 2)
    assert 0.0 <= result["auc"] <= 1.0
    assert 0.0 <= result["rolling_accuracy"] <= 1.0


def test_pipeline_list_steps_partial_fit():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    pipe = Pipeline([("scale", StandardScaler()), ("model", DecisionTreeClassifier(max_depth=2))])
    pipe.partial_fit(X, y, classes=np.array([0, 1]))
    assert pipe.predict(X).shape == (4,)


def test_stream_trainer_logs_memory_and_accuracy():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    trainer = StreamTrainer(DecisionTreeClassifier(max_depth=2))
    log = trainer.fit_chunk(X, y, classes=np.array([0, 1]))
    assert "memory_bytes" in log and "cumulative_accuracy" in log


def test_visualise_required_function_names_return_figures():
    fig1 = plot_metric_over_time([0.5, 0.7], title="Accuracy", ylabel="accuracy")
    fig2 = compare_models([0.5, 0.7], [0.6, 0.8], labels=("A", "B"))
    fig3 = plot_predictions_vs_ground_truth([0, 1], [0, 1])
    assert fig1 is not None and fig2 is not None and fig3 is not None
