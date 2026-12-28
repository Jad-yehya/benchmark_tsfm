"""The Objective scores the metrics of the task, then the dataset's own."""

import pytest

pytest.importorskip("benchopt")

from benchmark_utils.metrics import TASK_METRICS  # noqa: E402
from objective import Objective  # noqa: E402


def _set_data(task, **kwargs):
    obj = Objective()
    obj.set_data(X_train=[], y_train=None, X_test=[], y_test=[], task=task, **kwargs)
    return obj


def time_mase(y_true, forecast, **kwargs):
    return 0.0


@pytest.mark.parametrize("task", TASK_METRICS)
def test_task_metrics_are_the_default(task):
    assert _set_data(task).metrics == TASK_METRICS[task]


def test_new_task_metric_needs_no_dataset_change(monkeypatch):
    def new_metric(y_true, y_pred):
        return 0.0

    monkeypatch.setitem(TASK_METRICS["classification"], "new_metric", new_metric)
    assert _set_data("classification").metrics["new_metric"] is new_metric


def test_extra_metrics_come_after_the_task_metrics():
    obj = _set_data("forecasting", extra_metrics=[time_mase])
    assert list(obj.metrics) == [*TASK_METRICS["forecasting"], "time_mase"]
    assert "time_mase" not in TASK_METRICS["forecasting"]


def test_duplicate_metric_name_raises():
    mase = TASK_METRICS["forecasting"]["mase"]
    with pytest.raises(ValueError, match="Duplicate metric name: 'mase'"):
        _set_data("forecasting", extra_metrics=[mase])


def test_former_metrics_key_raises():
    with pytest.raises(TypeError, match="extra_metrics"):
        _set_data("classification", metrics=["accuracy"])
