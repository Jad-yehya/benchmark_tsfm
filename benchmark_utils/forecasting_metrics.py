"""Forecasting metrics: the tsradar default and one :class:`Protocol` per benchmark.

Public benchmarks agree on what a metric *is* (MASE, weighted quantile
loss, ...) but not on how they average it, treat missing values or
handle degenerate scales. A number scored "the GIFT-Eval way" can differ
from the same model's number scored "the fev way" by more than the gap
between models. This module therefore implements every metric once and
reproduces each benchmark through a :class:`Protocol`: a handful of
knobs that encode where the benchmarks really differ. The ``tsradar``
protocol is the default every forecasting dataset reports, under bare
names (``sql``, ``mase``, ``wql``). The parity metrics are registered as
``<protocol>_<metric>`` (e.g. ``gluonts_mase``, ``fev_sql``,
``time_crps``). Adding a benchmark means adding one :class:`Protocol`
to :data:`PROTOCOLS`.

Protocols
---------
``tsradar``
    The default. One value per (series, window, variate) cell, averaged
    over the cells of each series, then over series, so every series
    weighs the same. The scale lag is ``gluonts_seasonality(freq)``.
``gluonts``
    GIFT-Eval and BOOM. Both call gluonts 0.15.1 ``evaluate_model(...,
    axis=None, mask_invalid_label=True, allow_nan_forecast=False,
    seasonality=get_seasonality(freq))`` (src/gluonts/model/evaluation.py,
    src/gluonts/ev/{metrics,stats,aggregations,ts_stats}.py).
``fev``
    fev-bench, github.com/autogluon/fev at
    edcc51ad3c1f5db6148c31a5721788afdfb703dc (src/fev/metrics.py,
    src/fev/task.py), with the ``epsilon: 1.0`` that fev-bench's
    tasks.yaml sets on WAPE and WQL.
``time``
    TIME, github.com/zqiao11/TIME at
    6d3ba1150dfe8e551bc280cba2971bdb276f4f6b
    (``compute_per_window_metrics_from_quantiles`` in
    src/timebench/evaluation/metrics.py, aggregated as in
    scripts/compute_local_leaderboard.py).

What they share
---------------
The point forecast is the 0.5 quantile. Quantile metrics use the nine
levels 0.1, ..., 0.9 (see ``_level_columns`` for how they are picked from
the forecast) and the loss ``QL_q = 2 |(y - q̂) (1{q̂ >= y} - q)|``.
Scaled metrics divide by the seasonal-naive MAE ``s`` of each row's own
history ``x[:cutoff]``, one per (row, variate), where a row is one
(series, window) pair. A zero or undefined scale drops the affected
values. Missing (NaN) ground-truth steps never count, and a zero
denominator gives NaN. Everything is computed in float64.

Where they differ (the :class:`Protocol` knobs)
------------------------------------------------
=====================  ==========  ==========  ==========  ==========
knob                   tsradar     gluonts     fev         time
=====================  ==========  ==========  ==========  ==========
``unit``               series      all         window      cell
``history_nan``        pairwise    pairwise    pairwise    collapse
``short_history``      lag1        lag1        undefined   undefined
``invalid_forecast``   nan         nan         nan         propagate
``ratio_eps``          None        None        1.0         None
=====================  ==========  ==========  ==========  ==========

* ``unit``: what a value is computed over before averaging.
  ``all`` pools every (row, variate, step) into one value (gluonts
  ``axis=None``). ``window`` computes one value per (window, variate)
  over all the window's rows and steps, then takes ``np.mean`` over
  variates and then over windows, NaN propagating (fev). ``cell``
  computes one value per (row, variate), then ``np.nanmean`` over cells
  (TIME). ``series`` computes cells as ``cell``, then ``np.nanmean`` over
  the cells of each series and over series (tsradar).
* ``history_nan``: ``pairwise`` skips lag pairs with a missing end, so
  the lag never spans a gap (gluonts masked arrays, fev ``nanmean`` of
  the differences). ``collapse`` removes missing values first and
  differences what is left, so the lag spans gaps (TIME).
* ``short_history``: with ``m >= len(history)``, ``lag1`` falls back to
  lag 1 when ``m > len(history)`` (gluonts ``seasonal_error``; with
  ``m == len(history)`` there is no pair and the scale is undefined),
  ``undefined`` leaves the scale undefined.
* ``invalid_forecast``: gluonts and fev raise on a NaN forecast. Here,
  ``nan`` returns NaN for every metric of the protocol and warns, so a
  broken model never gets a better number. ``propagate`` lets NaNs flow
  through the arithmetic as TIME does: a NaN step makes its cell NaN,
  which then drops out of the task mean (MAPE and sMAPE drop only the
  step). With ``nan``, scaled metrics also skip non-finite scaled values
  (gluonts masked division, fev ``_safemean``); ``propagate`` keeps
  TIME's ``MAE / s``.
* ``ratio_eps``: ND / WAPE and the weighted quantile loss divide by
  ``|y|``. ``None`` divides sums (gluonts, TIME). A float divides means,
  flooring the denominator at ``eps`` (fev's
  ``np.maximum(mean |y|, epsilon)``).

Metrics
-------
The core metrics, per step and before the protocol's averaging, are
``mae`` (``|e|``), ``mse`` (``e²``), ``rmse`` (root of ``mse``, taken
per unit), ``mape`` (``|e| / |y|``), ``smape``
(``2 |e| / (|y| + |ŷ|)``), ``mase`` (``|e| / s``), ``nd`` (``Σ|e| /
Σ|y|``, fev's WAPE), ``wql`` (mean over levels of ``ΣQL_q / Σ|y|``,
GIFT-Eval's and TIME's CRPS, fev's WQL) and ``sql`` (mean over levels
of ``QL_q / s``, fev's SQL). ``mape`` and ``smape`` skip steps where
they are not finite (zero label), as gluonts and TIME do.

Windows (fev)
-------------
fev windows are global cutoffs shared by all series, scored one at a
time. Rows reach the metrics as (series, cutoff) pairs, so the
objective passes ``row_index``: per row, the series index and the
window's position **counted from the series end** (0 = last window).
Rows with the same position form one fev window. This matches fev
whenever the series end together, which is how the repo's loaders lay
windows out; a series with fewer windows lost its *early* ones, so it
still lines up with the others from the end.

Known deviations
----------------
* NaN or ±inf forecasts: gluonts and fev raise, we return NaN and warn
  (``invalid_forecast="nan"``). gluonts does not reject ±inf forecasts
  and drops them from scaled metrics; we treat them as invalid too.
* Missing labels are NaN only: gluonts also masks ±inf labels. A ratio
  whose labels are all zero gives NaN, where gluonts gives inf.
* Precision: gluonts computes in the dtype of its inputs (often
  float32). We always use float64, so values can differ from a float32
  upstream run at the float32 rounding level (~1e-7 relative).
"""

import warnings
from dataclasses import dataclass

import numpy as np

from benchmark_utils.forecasting_constants import (
    CANONICAL_QUANTILE_LEVELS,
    gluonts_seasonality,
)
from benchmark_utils.outputs import ForecastOutput


@dataclass(frozen=True)
class Protocol:
    """How one benchmark scores forecasts. See the module docstring."""

    name: str  # metric prefix
    # exposed metric name → core metric in ``_METRICS``; the first is the primary
    metrics: tuple
    unit: str  # "all" | "window" | "cell" | "series"
    history_nan: str = "pairwise"  # "pairwise" | "collapse"
    short_history: str = "undefined"  # "lag1" | "undefined"
    invalid_forecast: str = "nan"  # "nan" | "propagate"
    ratio_eps: "float | None" = None


_GIFT_EVAL_METRICS = (
    ("mase", "mase"),
    ("crps", "wql"),
    ("mae", "mae"),
    ("mse", "mse"),
    ("rmse", "rmse"),
    ("nd", "nd"),
    ("smape", "smape"),
    ("mape", "mape"),
)

PROTOCOLS = {
    p.name: p
    for p in (
        Protocol(
            name="tsradar",
            metrics=(("sql", "sql"), ("mase", "mase"), ("wql", "wql")),
            unit="series",
            short_history="lag1",
        ),
        Protocol(
            name="gluonts",
            metrics=_GIFT_EVAL_METRICS,
            unit="all",
            short_history="lag1",
        ),
        Protocol(
            name="fev",
            metrics=(("sql", "sql"), ("mase", "mase"), ("wql", "wql"), ("wape", "nd")),
            unit="window",
            ratio_eps=1.0,
        ),
        Protocol(
            name="time",
            metrics=_GIFT_EVAL_METRICS,
            unit="cell",
            history_nan="collapse",
            invalid_forecast="propagate",
        ),
    )
}


def protocol_metric_names(protocol: str) -> "tuple[str, ...]":
    """Registered metric names of ``protocol``, primary metric first."""
    return tuple(f"{protocol}_{name}" for name, _ in PROTOCOLS[protocol].metrics)


_MEDIAN = CANONICAL_QUANTILE_LEVELS.index(0.5)


def _level_columns(forecast: ForecastOutput, name: str):
    """Stacked (M, H, C, Q) quantiles and the column of each level 0.1..0.9.

    Levels match within 1e-6, so a superset (Chronos-2) works. A median-only
    forecast maps all nine levels to its single column. Any other missing
    level raises: quantiles are never interpolated.
    """
    if len(forecast.quantiles) != 1:
        forecast = forecast.flatten()
    if not forecast.quantiles:
        raise ValueError("ForecastOutput is empty — no predictions to score")
    quants = forecast.quantiles[0]
    levels = np.asarray(forecast.quantile_levels, dtype=np.float64)
    if levels.shape == (1,) and abs(levels[0] - 0.5) <= 1e-6:
        return quants, [0] * len(CANONICAL_QUANTILE_LEVELS)
    cols = []
    for q in CANONICAL_QUANTILE_LEVELS:
        match = np.flatnonzero(np.abs(levels - q) <= 1e-6)
        if match.size != 1:
            raise ValueError(
                f"{name} metrics need the quantile levels "
                f"{CANONICAL_QUANTILE_LEVELS} (or a median-only point forecast); "
                f"level {q} is missing from the forecast's {levels.tolist()}."
            )
        cols.append(int(match[0]))
    return quants, cols


class _Inputs:
    """Truth, forecast and validity, shared by every metric of one call."""

    def __init__(self, protocol: Protocol, y_true, forecast: ForecastOutput):
        self.quants, self.cols = _level_columns(forecast, protocol.name)
        self.gt = np.asarray(y_true, dtype=np.float64)  # (M, H, C)
        self.median = self.quantile(_MEDIAN)
        with np.errstate(invalid="ignore", over="ignore"):
            self.err = self.gt - self.median
        self.valid = ~np.isnan(self.gt)

    def quantile(self, k: int) -> np.ndarray:
        """(M, H, C) float64 forecast of level ``CANONICAL_QUANTILE_LEVELS[k]``."""
        return self.quants[..., self.cols[k]].astype(np.float64)

    def forecast_is_finite(self) -> bool:
        return bool(np.isfinite(self.quants[..., sorted(set(self.cols))]).all())


def _seasonal_scale(contexts, n_variates: int, seasonality: int, protocol):
    """(M, C) seasonal-naive MAE of each row's history, NaN where undefined or 0."""
    m = int(seasonality)
    scale = np.full((len(contexts), n_variates), np.nan)
    for row, ctx in enumerate(contexts):
        ctx = np.asarray(ctx, dtype=np.float64).reshape(len(ctx), -1)
        if protocol.history_nan == "collapse":
            for v in range(n_variates):
                c = ctx[~np.isnan(ctx[:, v]), v]
                if len(c) > m:
                    s = np.mean(np.abs(c[m:] - c[:-m]))
                    if s > 0:
                        scale[row, v] = s
            continue
        lag = 1 if protocol.short_history == "lag1" and m > len(ctx) else m
        if len(ctx) <= lag:
            continue
        diff = np.abs(ctx[lag:] - ctx[:-lag])
        keep = ~np.isnan(diff)
        with np.errstate(invalid="ignore", divide="ignore"):
            s = np.where(keep, diff, 0.0).sum(axis=0) / keep.sum(axis=0)
        scale[row] = np.where(s > 0, s, np.nan)
    return scale


def _quantile_losses(inp):
    """One (M, H, C) array of ``QL_q = 2 pinball_q`` per level."""
    losses = []
    for k, q in enumerate(CANONICAL_QUANTILE_LEVELS):
        diff = inp.gt - inp.quantile(k)
        losses.append(2 * np.maximum(q * diff, (q - 1.0) * diff))
    return losses


@dataclass(frozen=True)
class _Metric:
    kind: str  # "mean" of stat (/ s if scaled) | "ratio" of stat over |y|
    stat: object
    scaled: bool = False
    per_level: bool = False  # averaged over the nine quantile levels
    drop_nonfinite: bool = False
    post: object = None  # applied to each unit's value (sqrt for RMSE)


_METRICS = {
    "mae": _Metric("mean", lambda i: np.abs(i.err)),
    "mse": _Metric("mean", lambda i: i.err**2),
    "rmse": _Metric("mean", lambda i: i.err**2, post=np.sqrt),
    "mape": _Metric("mean", lambda i: np.abs(i.err / i.gt), drop_nonfinite=True),
    "smape": _Metric(
        "mean",
        lambda i: 2 * np.abs(i.err) / (np.abs(i.gt) + np.abs(i.median)),
        drop_nonfinite=True,
    ),
    "mase": _Metric("mean", lambda i: np.abs(i.err), scaled=True),
    "nd": _Metric("ratio", lambda i: np.abs(i.err)),
    "wql": _Metric("ratio", _quantile_losses, per_level=True),
    "sql": _Metric("mean", _quantile_losses, scaled=True, per_level=True),
}


class _Units:
    """Per-unit sums, as a (G, C) array: G is 1 (``unit="all"``, pooled
    over variates too), the number of windows (``"window"``) or of rows
    (``"cell"`` and ``"series"``)."""

    def __init__(self, unit: str, n_rows: int, row_index, name: str):
        self.unit = unit
        if unit not in ("window", "series"):
            return
        if row_index is None:
            raise ValueError(
                f"{name} needs each row's window: the objective passes it as "
                "the ``row_index`` keyword ((series, window from the end) "
                "per row of y_true)."
            )
        row_index = np.asarray(row_index).reshape(-1, 2)
        if len(row_index) != n_rows:
            raise ValueError(
                f"Got a row_index of {len(row_index)} rows for {n_rows} "
                "forecast windows."
            )
        self.series = row_index[:, 0]
        from_end = row_index[:, 1]
        self.windows = [np.flatnonzero(from_end == k) for k in np.unique(from_end)]

    def sum(self, values, keep):
        """Per-unit sum of ``values`` over the kept entries, and their count."""
        values = np.where(keep, values, 0.0)
        if self.unit in ("cell", "series"):
            return values.sum(axis=1), keep.sum(axis=1)
        if self.unit == "all":
            return values.sum().reshape(1, 1), keep.sum().reshape(1, 1)
        totals = [values[rows].sum(axis=(0, 1)) for rows in self.windows]
        counts = [keep[rows].sum(axis=(0, 1)) for rows in self.windows]
        return np.stack(totals), np.stack(counts)


def _combine(units: _Units, values) -> float:
    """Average (G, C) per-unit values into the task value."""
    if units.unit == "all":
        return float(values[0, 0])
    if units.unit == "window":
        return float(values.mean(axis=1).mean())
    with warnings.catch_warnings():  # all-NaN series or task give NaN quietly
        warnings.simplefilter("ignore", RuntimeWarning)
        if units.unit == "series":
            series = units.series
            values = [np.nanmean(values[series == s]) for s in np.unique(series)]
        return float(np.nanmean(values))


def _unit_values(p, metric, name, inp, contexts, seasonality, units):
    """(G, C) value of a core ``metric`` per unit (see :class:`_Units`)."""
    scale = None
    if metric.scaled:
        if contexts is None:
            raise ValueError(
                f"{name} needs the per-window history: the objective passes "
                "it as the ``contexts`` keyword (one array per row of y_true)."
            )
        if len(contexts) != inp.gt.shape[0]:
            raise ValueError(
                f"Got {len(contexts)} contexts for {inp.gt.shape[0]} forecast windows."
            )
        scale = _seasonal_scale(contexts, inp.gt.shape[2], seasonality, p)
    # The scale is constant over a cell: divide the cell's mean once, as TIME.
    scale_after = metric.scaled and p.unit in ("cell", "series")
    drop = metric.drop_nonfinite or (metric.scaled and p.invalid_forecast == "nan")
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        stats = metric.stat(inp)
        if metric.kind == "ratio":
            den, n_den = units.sum(np.abs(inp.gt), inp.valid)
        values = []
        for x in stats if metric.per_level else [stats]:
            if metric.scaled and not scale_after:
                x = x / scale[:, None, :]
            keep = inp.valid & np.isfinite(x) if drop else inp.valid
            total, n = units.sum(x, keep)
            if metric.kind == "mean":
                value = total / n
                if scale_after:
                    value = value / scale
            elif p.ratio_eps is not None:
                value = (total / n) / np.maximum(den / n_den, p.ratio_eps)
            else:
                value = np.where(den > 0, total / den, np.nan)
            values.append(value)
        if metric.per_level:
            value = np.stack(values, axis=-1).mean(axis=-1)
        else:
            value = values[0]
        return metric.post(value) if metric.post is not None else value


def protocol_unit_values(
    protocol: str,
    metric: str,
    y_true,
    forecast: ForecastOutput,
    contexts=None,
    seasonality=1,
    row_index=None,
):
    """Per-unit (G, C) values of a core ``metric``; no invalid-forecast rule."""
    p, name = PROTOCOLS[protocol], f"{protocol}_{metric}"
    inp = _Inputs(p, y_true, forecast)
    units = _Units(p.unit, inp.gt.shape[0], row_index, name)
    return _unit_values(p, _METRICS[metric], name, inp, contexts, seasonality, units)


def _make_metric(p: Protocol, name: str, core: str):
    def metric(
        y_true, forecast, contexts=None, seasonality=1, freq=None, row_index=None
    ):
        inp = _Inputs(p, y_true, forecast)
        if p.invalid_forecast == "nan" and not inp.forecast_is_finite():
            warnings.warn(
                f"{name}: the forecast has NaN or inf values, which {p.name} "
                "rejects; reporting NaN.",
                RuntimeWarning,
                stacklevel=2,
            )
            return float("nan")
        units = _Units(p.unit, inp.gt.shape[0], row_index, name)
        lag = gluonts_seasonality(freq) if p.name == "tsradar" else seasonality
        values = _unit_values(p, _METRICS[core], name, inp, contexts, lag, units)
        return _combine(units, values)

    metric.__name__ = metric.__qualname__ = name
    metric.__doc__ = f"``{core}`` scored as {p.name} does."
    return metric


# tsradar metrics under bare names, the parity ones as ``<protocol>_<metric>``
FORECASTING_METRICS = {
    name: _make_metric(PROTOCOLS["tsradar"], name, core)
    for name, core in PROTOCOLS["tsradar"].metrics
}
PROTOCOL_METRICS = {
    f"{p.name}_{exposed}": _make_metric(p, f"{p.name}_{exposed}", core)
    for p in PROTOCOLS.values()
    if p.name != "tsradar"
    for exposed, core in p.metrics
}
