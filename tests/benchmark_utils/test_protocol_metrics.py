"""Forecasting metrics: tsradar averaging, and ``gluonts_*`` / ``fev_*`` vs. upstream.

The expected values below were produced once by the real upstream scorers
on the inputs built by :func:`make_case`: gluonts 0.15.1
(``evaluate_forecasts`` with GIFT-Eval's arguments, multivariate rows split
with ``to_univariate``) and fev at edcc51ad (``Task.evaluation_summary``
with fev-bench's metric config), in float64 on the float32 inputs. Neither
package is a dependency, so they are hardcoded. ``time_*`` is checked
against the vendored upstream function in ``test_time_metrics.py``.
"""

import warnings
from pathlib import Path

import numpy as np
import pytest

from benchmark_utils.adapters.base import BaseTSFMAdapter
from benchmark_utils.covariates import Covariates
from benchmark_utils.outputs import ForecastOutput
from benchmark_utils.windowing import (
    window_contexts,
    window_row_index,
    windows_valid_mask,
)
from tests.dataset_protocols import METRICS, PROTOCOLS

# Chronos-2's 21 levels, as float32 (so they only match within 1e-6).
CHRONOS2_LEVELS = tuple(
    np.float32(
        [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
        + [0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99]
    ).tolist()
)
NINE_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def make_case(seed, n_variates, seasonality, levels):
    """A task with ragged windows and every NaN / degenerate-scale case.

    Windows follow fev-bench's layout: ``K`` global cutoffs ``H`` steps
    apart, anchored at each series end; a series keeps the windows with at
    least one past observation.
    """
    rng = np.random.default_rng(seed)
    H, K, C, amplitude = 6, 4, n_variates, 10.0
    lengths = [K * H + 30, K * H + 1, 2 * H + 3, H + 2, K * H + 15, K * H + 40, 3 * H]
    series, cutoffs, quantiles = [], [], []
    for i, T in enumerate(lengths):
        x = rng.normal(1.0, 0.5, size=(T, C)) * amplitude
        x[rng.random((T, C)) < 0.1] = np.nan  # gaps in history and labels
        cs = [T - (K - w) * H for w in range(K) if T - (K - w) * H >= 1]
        if i == 0:
            x[: cs[-1]] = 3.0 * amplitude  # constant history: zero scale
        if i == 1:
            x[1::2, 0] = np.nan  # every lag-1 pair has a NaN end
        if i == 2:
            x[cs[-1] :, 0] = np.nan  # all-NaN label window (variate 0)
        if i == 4:
            x[: cs[0], -1] = np.nan  # all-NaN history (last variate)
        if i == 5:
            x[cs[0] : cs[0] + H] = 0.0  # all-zero label window
        center = rng.normal(1.0, 0.5, size=(len(cs), H, C, 1)) * amplitude
        spread = rng.normal(0, 0.3 * amplitude, size=(len(cs), H, C, len(levels)))
        q = center + np.sort(spread, axis=-1)
        if i == 3:
            mid = len(levels) // 2
            q[0, 0] = q[0, 0, :, mid : mid + 1]  # degenerate quantiles
        series.append(x.astype(np.float32))
        cutoffs.append(cs)
        quantiles.append(q.astype(np.float32))
    return dict(
        series=series,
        cutoffs=cutoffs,
        quantiles=quantiles,
        levels=levels,
        H=H,
        seasonality=seasonality,
    )


# (case, upstream values). Case 0: univariate, Chronos-2 levels, history
# shorter than the season for some series. Case 1: bivariate, the nine
# levels, daily season on hourly data.
CASES = [
    (
        make_case(1, 1, 5, CHRONOS2_LEVELS),
        {
            "gluonts_mase": 0.9941664500733767,
            "gluonts_crps": 0.5673456960995416,
            "gluonts_mae": 8.474600174881163,
            "gluonts_mse": 116.48081779076911,
            "gluonts_rmse": 10.792627937197182,
            "gluonts_nd": 0.6355584361948409,
            "gluonts_smape": 0.7857367909824101,
            "gluonts_mape": 0.727665652195208,
            "fev_sql": 0.9317434820763635,
            "fev_mase": 1.0688810405273537,
            "fev_wql": 0.5783505545610811,
            "fev_wape": 0.6466849496541589,
        },
    ),
    (
        make_case(4, 2, 24, NINE_LEVELS),
        {
            "gluonts_mase": 1.363071471174737,
            "gluonts_crps": 0.528168418164953,
            "gluonts_mae": 8.10710589349542,
            "gluonts_mse": 107.5223373190901,
            "gluonts_rmse": 10.369297821891804,
            "gluonts_nd": 0.613148191006813,
            "gluonts_smape": 0.744112593322379,
            "gluonts_mape": 0.9619076265962048,
            "fev_sql": 1.1160096141377265,
            "fev_mase": 1.3369042941031917,
            "fev_wql": 0.544291332005133,
            "fev_wape": 0.6293396464224421,
        },
    ),
]


def _inputs(case, quantiles=None):
    """Objective-style inputs: (M, H, C) truth, forecast and metric kwargs."""
    H = case["H"]
    series, cutoffs = case["series"], case["cutoffs"]
    y_true = np.concatenate(
        [np.stack([x[c : c + H] for c in cs]) for x, cs in zip(series, cutoffs)]
    )
    forecast = ForecastOutput(
        quantiles=case["quantiles"] if quantiles is None else quantiles,
        quantile_levels=case["levels"],
    )
    kwargs = dict(
        contexts=[x[:c] for x, cs in zip(series, cutoffs) for c in cs],
        seasonality=case["seasonality"],
        freq="h",
        row_index=[
            (i, len(cs) - 1 - j) for i, cs in enumerate(cutoffs) for j in range(len(cs))
        ],
    )
    return y_true, forecast, kwargs


def _ours(case, names, quantiles=None):
    y_true, forecast, kwargs = _inputs(case, quantiles)
    return {name: METRICS[name](y_true, forecast, **kwargs) for name in names}


def _assert_close(ours, expected):
    for name, value in expected.items():
        np.testing.assert_allclose(
            ours[name], value, rtol=1e-10, atol=0, equal_nan=True, err_msg=name
        )


# --- tests -------------------------------------------------------------------


def test_matches_stored_reference():
    for case, expected in CASES:
        _assert_close(_ours(case, list(expected)), expected)


def test_nan_forecast_is_nan_with_warning():
    """Upstream raises; we report NaN, never a better number."""
    case, _ = CASES[1]
    quantiles = [q.copy() for q in case["quantiles"]]
    quantiles[1][0, 0, 0, :] = np.nan
    for name in ("sql", "mase", "gluonts_mase", "fev_sql", "time_mase"):
        with pytest.warns(RuntimeWarning, match="NaN or inf"):
            value = _ours(case, [name], quantiles)[name]
        assert np.isnan(value)


class _Replay(BaseTSFMAdapter):
    """Returns precomputed forecasts (leakage-free by construction)."""

    def __init__(self, forecast):
        self.forecast = forecast

    def predict(self, x):
        return self.forecast


def test_objective_passes_contexts_and_row_index():
    from benchopt.benchmark import Benchmark

    Objective = Benchmark(Path(__file__).parents[2]).get_benchmark_objective()
    case, expected = CASES[1]
    H = case["H"]
    series, cutoffs = case["series"], case["cutoffs"]
    obj = Objective.get_instance()
    obj.set_data(
        X_train=[x[: cs[0]] for x, cs in zip(series, cutoffs)],
        y_train=None,
        X_test=series,
        y_test=[np.stack([x[c : c + H] for c in cs]) for x, cs in zip(series, cutoffs)],
        cutoff_indexes=cutoffs,
        covariates=Covariates(),
        task="forecasting",
        metrics=[],
        protocol=PROTOCOLS["gluonts"],
        prediction_length=H,
        freq="H",
        seasonality=case["seasonality"],
    )
    forecast = ForecastOutput(
        quantiles=case["quantiles"], quantile_levels=case["levels"]
    )
    result = obj.evaluate_result(_Replay(forecast))
    _assert_close(result, {k: v for k, v in expected.items() if k in result})
    assert result["value"] == result["gluonts_mase"]
    assert "gluonts_crps" in result and "fev_sql" not in result


def _point_forecast(point):
    """Median-only ForecastOutput of the (M, H, C) ``point``."""
    point = np.asarray(point, dtype=np.float64)
    return ForecastOutput(quantiles=[point[..., None]], quantile_levels=[0.5])


def _fev(name, y_true, forecast, seasonality, series_list, cutoffs, nan_masks=None):
    """``fev_<name>`` called with the keywords the objective passes."""
    if nan_masks is not None:
        valid = windows_valid_mask(nan_masks, cutoffs, y_true.shape)
        y_true = np.where(valid, y_true, np.nan)
    return METRICS[f"fev_{name}"](
        y_true,
        forecast,
        seasonality=seasonality,
        contexts=window_contexts(series_list, cutoffs, nan_masks),
        row_index=window_row_index(cutoffs),
    )


def test_fev_wql_floors_the_scale_at_one():
    series_list = [np.zeros((3, 1))]
    y_true = np.zeros((1, 1, 1))
    forecast = _point_forecast(np.full((1, 1, 1), 0.5))
    assert _fev("wql", y_true, forecast, 1, series_list, [[2]]) == pytest.approx(0.5)


def test_fev_metrics_skip_imputed_targets_and_history():
    # The series had a NaN at index 1 (history) and 4 (target), imputed
    # to 0: the fev metrics score as if they were still missing.
    series_list = [np.array([[1.0], [0.0], [3.0], [5.0], [0.0], [9.0]])]
    nan_masks = [np.array([[False], [True], [False], [False], [True], [False]])]
    cutoffs = [[4]]
    y_true = series_list[0][4:][None]  # (1, 2, 1): imputed 0, then 9
    forecast = _point_forecast(np.full_like(y_true, 7.0))
    # scale: only |5 - 3| = 2 survives; target: only |9 - 7| = 2
    for name in ("mase", "sql"):
        value = _fev(name, y_true, forecast, 1, series_list, cutoffs, nan_masks)
        assert value == pytest.approx(1.0)
    # 2 * 0.5 * 2 / |9|
    value = _fev("wql", y_true, forecast, 1, series_list, cutoffs, nan_masks)
    assert value == pytest.approx(2.0 / 9.0)


def _tsradar(name, y_true, forecast, contexts, row_index, freq="D"):
    return METRICS[name](
        y_true, forecast, contexts=contexts, row_index=row_index, freq=freq
    )


def test_tsradar_weighs_every_series_the_same():
    # Series 0: one window, scale 1, |err| 3. Series 1: five windows, scale 2,
    # |err| 1..5. Daily data: gluonts lag 1.
    contexts = [np.arange(10.0)[:, None]] + [2 * np.arange(10.0)[:, None]] * 5
    row_index = [(0, 0)] + [(1, k) for k in range(5)]
    err = np.array([3.0, 1, 2, 3, 4, 5])
    y_true = np.zeros((6, 2, 1))
    forecast = _point_forecast(-err[:, None, None] * np.ones((6, 2, 1)))
    expected = np.mean([3.0, np.mean(err[1:] / 2)])
    assert _tsradar("mase", y_true, forecast, contexts, row_index) == pytest.approx(
        expected
    )


def test_tsradar_averages_cells_within_series_then_series():
    # Daily lag 1, variate v has scale v + 1, so cell value = |err| / (v + 1).
    # Series 0 cells: 1, 1 (window 1) and 3, 2 (window 0). Series 1: 5, 3.
    contexts = [np.arange(10.0)[:, None] * [1.0, 2.0]] * 3
    row_index = [(0, 1), (0, 0), (1, 0)]
    err = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    y_true = np.zeros((3, 1, 2))
    forecast = _point_forecast(-err[:, None, :])
    expected = np.mean([np.mean([1.0, 1.0, 3.0, 2.0]), np.mean([5.0, 3.0])])
    assert _tsradar("mase", y_true, forecast, contexts, row_index) == pytest.approx(
        expected
    )


def test_tsradar_scale_falls_back_to_lag_1_on_short_history():
    # Hourly lag 24 with a 24-step history: lag 1 gives scale 1.
    contexts = [np.arange(24.0)[:, None]]
    forecast = _point_forecast(np.full((1, 1, 1), 3.0))
    value = _tsradar("mase", np.zeros((1, 1, 1)), forecast, contexts, [(0, 0)], "h")
    assert value == pytest.approx(3.0)


def _one_window_per_series(seed, levels):
    rng = np.random.default_rng(seed)
    M_, H, C = 4, 6, 2
    contexts = [rng.normal(size=(50, C)) for _ in range(M_)]
    y_true = rng.normal(size=(M_, H, C))
    quantiles = np.sort(rng.normal(size=(M_, H, C, len(levels))), axis=-1)
    forecast = ForecastOutput(quantiles=[quantiles], quantile_levels=levels)
    return y_true, forecast, contexts, [(i, 0) for i in range(M_)]


def test_tsradar_mase_matches_time_mase_with_one_window_per_series():
    y_true, forecast, contexts, row_index = _one_window_per_series(0, NINE_LEVELS)
    ours = _tsradar("mase", y_true, forecast, contexts, row_index, freq="h")
    time = METRICS["time_mase"](y_true, forecast, contexts=contexts, seasonality=24)
    assert ours == pytest.approx(time, rel=1e-12)


def test_tsradar_sql_equals_mase_for_a_median_only_forecast():
    y_true, forecast, contexts, row_index = _one_window_per_series(1, (0.5,))
    sql = _tsradar("sql", y_true, forecast, contexts, row_index)
    assert sql == pytest.approx(_tsradar("mase", y_true, forecast, contexts, row_index))


def test_tsradar_drops_zero_scale_cells_and_all_nan_series():
    # Series 0: a constant-history window (zero scale) and a window with
    # scale 1 and |err| 2. Series 1: a NaN label. Series 2: scale 1, |err| 4.
    # Series 3: an inf label, missing too.
    ramp, flat = np.arange(10.0)[:, None], np.ones((10, 1))
    contexts = [flat, ramp, ramp, ramp, ramp]
    row_index = [(0, 1), (0, 0), (1, 0), (2, 0), (3, 0)]
    y_true = np.array([0.0, 0.0, np.nan, 0.0, np.inf])[:, None, None]
    forecast = _point_forecast(np.array([5.0, 2.0, 1.0, 4.0, 1.0])[:, None, None])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for name in ("mase", "sql"):
            value = _tsradar(name, y_true, forecast, contexts, row_index)
            assert value == pytest.approx(3.0)


def test_tsradar_scale_skips_inf_in_history():
    # A ramp with one inf step: the pairs touching it are skipped, scale 1.
    context = np.arange(10.0)[:, None]
    context[5] = np.inf
    y_true = np.zeros((1, 1, 1))
    forecast = _point_forecast(np.full((1, 1, 1), 2.0))
    value = _tsradar("mase", y_true, forecast, [context], [(0, 0)])
    assert value == pytest.approx(2.0)
