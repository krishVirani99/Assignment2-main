import numpy as np
import pytest

from numcompute_stream.io import load_csv, stream_chunks, train_test_split


def test_load_csv_with_header_and_named_target(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("a,b,label\n1,2,0\n3,4,1\n", encoding="utf-8")
    X, y, header = load_csv(path, target_column="label", return_header=True)
    assert X.shape == (2, 2)
    assert np.array_equal(y, np.array([0.0, 1.0]))
    assert header == ["a", "b"]


def test_load_csv_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_csv(tmp_path / "missing.csv")


def test_stream_chunks_yields_expected_sizes():
    X = np.arange(20).reshape(10, 2)
    y = np.arange(10)
    chunks = list(stream_chunks(X, y, chunk_size=4))
    assert len(chunks) == 3
    assert chunks[0][0].shape == (4, 2)
    assert chunks[-1][0].shape == (2, 2)


def test_train_test_split_shapes_are_consistent():
    X = np.arange(40).reshape(20, 2)
    y = np.arange(20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=1)
    assert X_train.shape[0] == y_train.shape[0]
    assert X_test.shape[0] == y_test.shape[0]
    assert X_test.shape[0] == 5


def test_stream_chunks_rejects_bad_chunk_size():
    X = np.arange(6).reshape(3, 2)
    with pytest.raises(ValueError):
        list(stream_chunks(X, chunk_size=0))
