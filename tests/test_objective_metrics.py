"""The Objective scores the metrics of the task, then the dataset's own."""

import pytest

pytest.importorskip("benchopt")

from benchmark_utils.metrics import TASK_METRICS  # noqa: E402
from objective import Objective  # noqa: E402


def _set_data(task, **kwargs):
    obj = Objective()
    obj.set_data(X_train=[], y_train=None, X_test=[], y_test=[], task=task, **kwargs)
    return obj


@pytest.mark.parametrize("task", TASK_METRICS)
def test_task_metrics_are_scored_by_default(task, monkeypatch):
    # A metric added in benchmark_utils.metrics reaches every dataset of its task.
    monkeypatch.setitem(TASK_METRICS[task], "new_metric", lambda *a, **k: 0.0)
    assert _set_data(task).metrics == TASK_METRICS[task]


def test_duplicate_metric_name_raises():
    mase = TASK_METRICS["forecasting"]["mase"]
    with pytest.raises(ValueError, match="Duplicate metric name: 'mase'"):
        _set_data("forecasting", extra_metrics=[mase])


def test_metrics_key_raises():
    with pytest.raises(TypeError, match="extra_metrics"):
        _set_data("classification", metrics=["accuracy"])
