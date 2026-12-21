"""Objective of TSRadar, shared by the four tasks.

Each dataset declares its task (forecasting, classification, anomaly
detection or event detection). The data contract is documented in
:meth:`Objective.set_data` (what ``Dataset.get_data`` returns),
:meth:`Objective.get_objective` (what a solver receives) and
:meth:`Objective.evaluate_result` (what a solver returns and how it is
scored).
"""

import time
from typing import Any

import numpy as np
from benchopt import BaseObjective

from benchmark_utils.metrics import (  # noqa: F401  (re-exported)
    ALL_METRICS,
    HIGHER_IS_BETTER,
    is_higher_better,
)
from benchmark_utils.windowing import (
    window_contexts,
    window_row_index,
    windows_valid_mask,
)


class Objective(BaseObjective):
    name = "TSFM Benchmark"
    url = "https://github.com/benchopt/benchmark_tsfm"
    min_benchopt_version = "1.10.1"

    # Shared requirements across ALL solvers — solvers declare model-specific
    # extras in their own ``requirements`` list.
    requirements = ["pip::scikit-learn>=1.8", "pip::bencheval==0.1.0"]

    sampling_strategy = "run_once"

    # Minimal config for ``benchopt test``
    test_config = {
        "dataset": {
            "name": [
                "monash",
                "time",
                "gifteval",
                "ucr",
                "yahoo",
                "mitdb",
                "dummy-classification",
                "dummy-eeg",
            ],
            "debug": True,
        }
    }

    # ------------------------------------------------------------------
    # Data ingestion
    # ------------------------------------------------------------------

    def set_data(
        self,
        X_train,
        y_train,
        X_test,
        y_test,
        task,
        metrics,
        cutoff_indexes=None,
        covariates=None,
        **meta,
    ):
        """Store the data returned by ``Dataset.get_data``.

        Parameters
        ----------
        X_train : list of np.ndarray of shape (T_i, C)
            Training series, one array per series, even when univariate.
            For forecasting, solvers carve their own windows out of them.
        y_train : None, np.ndarray or list of np.ndarray
            ``None`` for forecasting and anomaly detection. ``(N,)`` integer
            labels for classification. For event detection, one
            ``(N_i, 2+K)`` float array of boxes per series.
        X_test : list of np.ndarray of shape (T_i, C)
            Test series. For forecasting, full series: the model must only
            read ``x[:cutoff]`` for each cutoff.
        y_test : np.ndarray or list of np.ndarray
            Forecasting: one ``(n_cutoffs, H, C)`` array per series.
            Classification: ``(M,)`` integer labels. Anomaly detection: one
            ``(T_j,)`` binary array per series. Event detection: one
            ``(N_j, 2+K)`` float array of boxes per series.
        task : {"forecasting", "classification", "anomaly_detection", \
"event_detection"}
            The task of the dataset.
        metrics : list of str
            Names from ``benchmark_utils.metrics.ALL_METRICS``. The first one
            is reported as ``value``.
        cutoff_indexes : list of list of int, optional
            Forecasting only: the cutoffs of each test series.
        covariates : Covariates, optional
            Forecasting only: static, past and future covariates.
        **meta
            Passed on to the solver: ``prediction_length`` and ``freq`` for
            forecasting, ``n_classes`` for classification and event
            detection.
        """
        from benchmark_utils.covariates import Covariates

        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.cutoff_indexes = cutoff_indexes
        self.covariates = covariates if covariates is not None else Covariates()
        self.task = task
        self.metrics = metrics
        self.meta = meta  # freq, prediction_length, n_classes, …

    # ------------------------------------------------------------------
    # Passed to the solver
    # ------------------------------------------------------------------

    def get_objective(self):
        """Return the arguments of ``Solver.set_objective``.

        The solver sees the training data, the task and ``meta``, never the
        test data: the objective evaluates the adapter on it.
        """
        return dict(
            X_train=self.X_train,
            y_train=self.y_train,
            task=self.task,
            **self.meta,
        )

    # ------------------------------------------------------------------
    # Evaluation — objective calls adapter.predict(), not the solver
    # ------------------------------------------------------------------

    def evaluate_result(self, model):
        """Score the adapter returned by ``Solver.get_result``.

        Parameters
        ----------
        model : BaseTSFMAdapter
            Fitted adapter, see ``benchmark_utils.adapters.base`` for the
            ``predict`` signature of each task. It predicts here, so the
            inference is timed.

        Returns
        -------
        result : dict
            One value per name of ``metrics``, and ``predict_time``. For
            forecasting, also ``value`` (the first metric) and ``leakage``:
            a model whose forecasts depend on targets past the cutoff gets
            ``leakage = 1`` and every metric ``+inf``.
        """
        # The adapter predicts here, so the inference cost is timed here. The
        # forecasting leakage probe is left out of it.
        start = time.perf_counter()
        match self.task:
            case "forecasting":
                result = self._eval_forecasting(model)
            case "classification":
                result = self._eval_classification(model)
            case "anomaly_detection":
                result = self._eval_anomaly_detection(model)
            case "event_detection":
                result = self._eval_event_detection(model)
            case _:
                raise ValueError(f"Unknown task: {self.task!r}")
        result.setdefault("predict_time", time.perf_counter() - start)
        return result

    # --- forecasting ---------------------------------------------------

    def _eval_forecasting(self, model):
        from benchmark_utils.inputs import ForecastInput
        from benchmark_utils.leakage import detect_forecast_leakage

        # cutoff_indexes is Optional on the objective but always set for
        # forecasting datasets.
        assert self.cutoff_indexes is not None
        forecast_input = ForecastInput(
            x=self.X_test,
            cutoff_indexes=self.cutoff_indexes,
            covariates=self.covariates,
        )

        # Disqualify models that peek at the future target. A leakage-free
        # forecaster's output is invariant to changes beyond each cutoff;
        # any sensitivity to the future means the reported metrics would be
        # invalid, so we surface ``leakage=1`` and set every metric to +inf
        # (the worst value, since benchopt minimises).
        start = time.perf_counter()
        output = model.predict(forecast_input)
        predict_time = time.perf_counter() - start
        report = detect_forecast_leakage(model, forecast_input, baseline=output)
        if report.leaked:
            return {name: float("inf") for name in self.metrics} | {
                "value": float("inf"),
                "leakage": 1.0,
                "predict_time": predict_time,
            }

        forecast = output.flatten()  # (M, H, C, Q)

        # Concatenate per-series targets into a single (M, H, C) array, in the
        # same order the flattened forecast iterates (series-major, cutoff-minor).
        y_true = np.concatenate([np.asarray(yt) for yt in self.y_test], axis=0)

        # Imputed targets (``nan_mask``) are scored as missing.
        nan_masks = self.meta.get("nan_mask")
        valid_mask = None
        if nan_masks:
            valid_mask = windows_valid_mask(
                nan_masks, self.cutoff_indexes, y_true.shape
            )
            y_true = np.where(valid_mask, y_true, np.nan)

        # Per-row history ``x[:cutoff]``, NaN where imputed, aligned with
        # the rows of ``y_true``. Metrics that scale by each window's own
        # history (e.g. ``time_mase``, ``fev_mase``) read it.
        contexts = window_contexts(self.X_test, self.cutoff_indexes, nan_masks)
        # Per-row (series index, window index counted from the series end,
        # 0 = last window). Metrics that score each window on its own
        # (e.g. ``fev_*``) group rows by it; the others ignore it.
        row_index = window_row_index(self.cutoff_indexes)
        kwargs = dict(
            y_train=self.X_train,
            seasonality=self.meta.get("seasonality", 1),
            alpha=self.meta.get("mcis_alpha", 0.05),
            series_list=self.X_test,
            cutoff_indexes=self.cutoff_indexes,
            nan_masks=nan_masks,
            valid_mask=valid_mask,
            contexts=contexts,
            row_index=row_index,
        )
        result = {
            name: ALL_METRICS[name](y_true, forecast, **kwargs) for name in self.metrics
        }
        result["leakage"] = 0.0
        result["predict_time"] = predict_time
        # benchopt's stopping criterion monitors a single 'value' key; expose
        # the primary requested metric under that name (mirrors the leakage
        # path above, which sets value=inf as the worst possible score).
        result["value"] = result[self.metrics[0]]
        return result

    # --- classification ------------------------------------------------

    def _eval_classification(self, model):
        y_pred = np.asarray(model.predict(self.X_test))
        y_true = np.asarray(self.y_test)

        result = {}
        for name in self.metrics:
            result[name] = ALL_METRICS[name](y_true, y_pred)
        return result

    # --- event detection -----------------------------------------------

    def _eval_event_detection(self, model):
        # model.predict returns (N, 2+K) float array per series
        preds = [np.asarray(model.predict(x)) for x in self.X_test]

        result = {}
        for name in self.metrics:
            result[name] = ALL_METRICS[name](self.y_test, preds)
        return result

    # --- anomaly detection ---------------------------------------------

    def _eval_anomaly_detection(self, model):
        # model.predict returns (T_j,) float scores per series
        scores = [np.asarray(model.predict(x)) for x in self.X_test]

        result = {}
        for name in self.metrics:
            result[name] = ALL_METRICS[name](self.y_test, scores)
        return result

    # ------------------------------------------------------------------
    # benchopt helpers
    # ------------------------------------------------------------------

    def get_one_result(self):
        """Return a minimal valid result for benchopt's internal checks."""
        from benchmark_utils.adapters.base import BaseTSFMAdapter
        from benchmark_utils.outputs import ForecastOutput

        class _ConstantAdapter(BaseTSFMAdapter):
            def __init__(self, task, meta):
                self._task = task
                self._meta = meta

            def predict(self, x: Any):  # union not narrowable by self._task
                if self._task == "forecasting":
                    H = self._meta.get("prediction_length", 1)
                    qs = []
                    for series, cutoffs in zip(x.x, x.cutoff_indexes):
                        C = series.shape[1] if series.ndim == 2 else 1
                        qs.append(np.zeros((len(cutoffs), H, C, 1), dtype=np.float32))
                    return ForecastOutput(quantiles=qs, quantile_levels=(0.5,))
                elif self._task == "classification":
                    return np.zeros(len(x), dtype=np.int64)
                elif self._task == "anomaly_detection":
                    return np.zeros(x.shape[0], dtype=np.float32)
                elif self._task == "event_detection":
                    return np.zeros((0, 2 + self._meta.get("n_classes", 1)))

        return {"model": _ConstantAdapter(self.task, self.meta)}
