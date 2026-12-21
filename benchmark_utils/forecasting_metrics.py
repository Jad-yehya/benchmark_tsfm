"""Forecasting metrics: the tsradar default and one ``Protocol`` per benchmark.

They are described in doc/metrics.rst, :ref:`forecasting-metrics`."""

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
    """How one benchmark scores forecasts. Its knobs are described in the doc."""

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
