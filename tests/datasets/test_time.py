"""Offline tests for the TIME dataset."""

import inspect
from pathlib import Path

import numpy as np
import pyarrow as pa
from benchopt.benchmark import Benchmark

from benchmark_utils.windowing import forecast_metric_inputs


BENCHMARK_DIR = Path(__file__).parents[2]
(Dataset,) = Benchmark(BENCHMARK_DIR).check_dataset_patterns(["TIME"], class_only=True)
time_ds = inspect.getmodule(Dataset)


def _write_arrow(path, targets, freq):
    """Write a tiny HF-style (IPC stream) arrow file."""
    table = pa.table(
        {
            "item_id": [f"item_{i}" for i in range(len(targets))],
            "freq": [freq] * len(targets),
            "target": targets,
        }
    )
    with pa.OSFile(str(path), "wb") as sink:
        with pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
    return str(path)


def test_undefined_term_skips(monkeypatch):
    monkeypatch.setattr(
        time_ds,
        "_tasks",
        lambda: {"Crypto/D": dict(test_length=273, terms={"short": 30})},
    )
    long = Dataset.get_instance(dataset_name="Crypto/D", term="long")
    short = Dataset.get_instance(dataset_name="Crypto/D", term="short")
    assert "term 'long'" in long.skip()
    assert short.skip() is None


def test_get_data_end_to_end(monkeypatch, tmp_path):
    a = np.arange(600, dtype=np.float32).reshape(2, 300)
    f = _write_arrow(tmp_path / "data-00000-of-00001.arrow", [a.tolist()], "D")
    monkeypatch.setattr(
        time_ds,
        "_tasks",
        lambda: {"Crypto/D": dict(test_length=273, terms={"short": 30})},
    )
    monkeypatch.setattr(Dataset, "_snapshot", lambda self: [f])
    data = Dataset.get_instance(dataset_name="Crypto/D", term="short").get_data()
    assert data["prediction_length"] == 30
    assert data["freq"] == "D"
    assert data["task"] == "forecasting"
    assert data["cutoff_indexes"] == [[27 + 30 * w for w in range(9)]]
    assert data["X_train"][0].shape == (27, 2)
    assert data["y_test"][0].shape == (9, 30, 2)
    assert data["metrics"][0] == "sql"  # the objective's ``value``
    names = [getattr(m, "__name__", m) for m in data["metrics"]]
    assert names == ["sql", "mase", "wql"] + [
        f"time_{exposed}" for exposed, _ in time_ds.PROTOCOL.metrics
    ]
    assert data["seasonality"] == 1  # gluonts: D -> 1
    assert "nan_mask" not in data


def test_nan_imputed_and_restored_for_metrics():
    T, test_length, H = 40, 20, 5
    raw = np.arange(2 * T, dtype=np.float32).reshape(T, 2)
    raw[:3, 0] = np.nan  # leading gap
    raw[10:12, 1] = np.nan  # gap in the history
    raw[25:27, 0] = np.nan  # gap in a target window
    data = time_ds._build_time_splits([raw], test_length, H)
    for key in ("X_train", "X_test", "y_test"):
        assert not np.isnan(data[key][0]).any(), key

    # The objective restores the raw truth and histories from ``nan_mask``.
    cutoffs = data["cutoff_indexes"]
    y_true, kwargs = forecast_metric_inputs(
        data["X_test"], data["y_test"], cutoffs, data["nan_mask"]
    )
    expected = np.stack([raw[c : c + H] for c in cutoffs[0]])
    np.testing.assert_array_equal(y_true, expected)
    for ctx, c in zip(kwargs["contexts"], cutoffs[0]):
        np.testing.assert_array_equal(ctx, raw[:c])
