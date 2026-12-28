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

# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def _seasonal_scale(contexts, n_variates: int, seasonality: int, protocol):
    """(M, C) seasonal-naive MAE of each row's history, NaN where undefined or 0."""
    period = int(seasonality)
    scale = np.full((len(contexts), n_variates), np.nan)
    for row, ctx in enumerate(contexts):
        ctx = np.asarray(ctx, dtype=np.float64).reshape(len(ctx), -1)
        if protocol.history_nan == "collapse":
            for v in range(n_variates):
                c = ctx[np.isfinite(ctx[:, v]), v]
                if len(c) > period:
                    s = np.mean(np.abs(c[period:] - c[:-period]))
                    if s > 0:
                        scale[row, v] = s
            continue
        lag = 1 if protocol.short_history == "lag1" and period >= len(ctx) else period
        if len(ctx) <= lag:
            continue
        diff = np.abs(ctx[lag:] - ctx[:-lag])
        keep = np.isfinite(diff)
        with np.errstate(invalid="ignore", divide="ignore"):
            s = np.where(keep, diff, 0.0).sum(axis=0) / keep.sum(axis=0)
        scale[row] = np.where(s > 0, s, np.nan)
    return scale


def _quantile_losses(inp):
    """One (M, H, C) array of ``QL_q = 2 pinball_q`` per level."""
    losses = []
    for q in CANONICAL_QUANTILE_LEVELS:
        diff = inp.gt - inp.quantile_level(q)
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

# ---------------------------------------------------------------------------
# Inputs and aggregation
# ---------------------------------------------------------------------------


class _ScoreInputs:
    """Truth, forecast and validity, shared by every metric of one call."""

    def __init__(self, name: str, y_true, forecast: ForecastOutput):
        self.quants, self.cols = self._level_columns(forecast, name)
        self.gt = np.asarray(y_true, dtype=np.float64)  # (M, H, C)
        self.median = self.quantile_level(0.5)
        with np.errstate(invalid="ignore", over="ignore"):
            self.err = self.gt - self.median
        self.valid = np.isfinite(self.gt)

    @staticmethod
    def _level_columns(forecast: ForecastOutput, name: str):
        """Stacked (M, H, C, Q) quantiles and the column of each level 0.1..0.9."""
        if len(forecast.quantiles) != 1:
            forecast = forecast.flatten()
        if not forecast.quantiles:
            raise ValueError("ForecastOutput is empty, no predictions to score")
        quants = forecast.quantiles[0]
        levels = np.asarray(forecast.quantile_levels, dtype=np.float64)
        if levels.shape == (1,) and abs(levels[0] - 0.5) <= 1e-6:
            return quants, dict.fromkeys(CANONICAL_QUANTILE_LEVELS, 0)
        cols = {}
        for q in CANONICAL_QUANTILE_LEVELS:
            match = np.flatnonzero(np.abs(levels - q) <= 1e-6)
            if match.size != 1:
                raise ValueError(
                    f"{name} metrics need the quantile levels "
                    f"{CANONICAL_QUANTILE_LEVELS} (or a median-only point forecast). "
                    f"Level {q} is missing from the forecast's {levels.tolist()}."
                )
            cols[q] = int(match[0])
        return quants, cols

    def quantile_level(self, q: float) -> np.ndarray:
        """(M, H, C) float64 forecast of quantile level ``q``."""
        return self.quants[..., self.cols[q]].astype(np.float64)

    def forecast_is_finite(self) -> bool:
        cols = sorted(set(self.cols.values()))
        return bool(np.isfinite(self.quants[..., cols]).all())


class _Aggregation:
    """Average (M, H, C) values over the units of a protocol.

    ``sum`` gives (G, C) per-unit totals: G is 1 for ``"all"`` (pooled over
    variates too), the number of windows for ``"window"`` and the number of
    rows for ``"cell"`` and ``"series"``. ``combine`` averages them into one value.
    """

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
        if unit == "window":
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

    def combine(self, values) -> float:
        """Average (G, C) per-unit values into the task value."""
        if self.unit == "all":
            return float(values[0, 0])
        if self.unit == "window":
            return float(values.mean())
        with warnings.catch_warnings():  # all-NaN series or task give NaN quietly
            warnings.simplefilter("ignore", RuntimeWarning)
            if self.unit == "series":
                # Mean of each series over its rows and variates, NaN skipped.
                _, series = np.unique(self.series, return_inverse=True)
                ok = ~np.isnan(values)
                total = np.bincount(series, np.where(ok, values, 0.0).sum(axis=1))
                values = total / np.bincount(series, ok.sum(axis=1))
            return float(np.nanmean(values))


def _unit_values(p, metric, name, inp, contexts, seasonality, agg):
    """Compute ``metric`` once per unit of protocol ``p`` (one per window,
    cell or series, or one in total), as a (n_units, C) array."""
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
    drop = metric.drop_nonfinite or metric.scaled
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        stats = metric.stat(inp)
        if metric.kind == "ratio":
            den, n_den = agg.sum(np.abs(inp.gt), inp.valid)
        values = []
        for x in stats if metric.per_level else [stats]:
            if metric.scaled and not scale_after:
                x = x / scale[:, None, :]
            keep = inp.valid & np.isfinite(x) if drop else inp.valid
            total, n = agg.sum(x, keep)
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


# ---------------------------------------------------------------------------
# Protocols
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Protocol:
    """Protocol to score forecasts on one dataset.

    To match published protocols, the ways to impute or average are described in
    https://benchopt.github.io/tsradar/metrics.html#parity-protocols.
    The defaults are tsradar's.
    """

    name: str  # metric prefix
    # (exposed name, core metric in ``_METRICS``), primary first
    metrics: tuple[tuple[str, str], ...]
    unit: str = "series"  # "all" | "window" | "cell" | "series"
    history_nan: str = "pairwise"  # "pairwise" | "collapse"
    short_history: str = "lag1"  # "lag1" | "undefined"
    ratio_eps: "float | None" = None


# The default, reported the same way on every forecasting dataset. A dataset
# that reproduces a benchmark also defines that benchmark's ``Protocol``, which
# aligns each metric with the way the benchmark computes it.
TSRADAR = Protocol(
    name="tsradar", metrics=(("sql", "sql"), ("mase", "mase"), ("wql", "wql"))
)

# The metrics gluonts reports, scored by GIFT-Eval and TIME.
GLUONTS_METRICS = (
    ("mase", "mase"),
    ("crps", "wql"),
    ("mae", "mae"),
    ("mse", "mse"),
    ("rmse", "rmse"),
    ("nd", "nd"),
    ("smape", "smape"),
    ("mape", "mape"),
)


def protocol_unit_values(
    p: Protocol,
    metric: str,
    y_true,
    forecast: ForecastOutput,
    contexts=None,
    seasonality=1,
    row_index=None,
):
    """Per-unit (G, C) values of a core ``metric``, no invalid-forecast rule."""
    name = f"{p.name}_{metric}"
    inp = _ScoreInputs(name, y_true, forecast)
    agg = _Aggregation(p.unit, inp.gt.shape[0], row_index, name)
    return _unit_values(p, _METRICS[metric], name, inp, contexts, seasonality, agg)


def _make_metric(p: Protocol, name: str, core: str):
    def metric(
        y_true, forecast, contexts=None, seasonality=1, freq=None, row_index=None
    ):
        inp = _ScoreInputs(name, y_true, forecast)
        if not inp.forecast_is_finite():
            warnings.warn(
                f"{name}: the forecast has NaN or inf values, which {p.name} "
                "rejects; reporting NaN.",
                RuntimeWarning,
                stacklevel=2,
            )
            return float("nan")
        agg = _Aggregation(p.unit, inp.gt.shape[0], row_index, name)
        lag = seasonality
        if p == TSRADAR and _METRICS[core].scaled:
            lag = gluonts_seasonality(freq)
        values = _unit_values(p, _METRICS[core], name, inp, contexts, lag, agg)
        return agg.combine(values)

    metric.__name__ = metric.__qualname__ = name
    metric.__doc__ = f"``{core}`` scored as {p.name} does."
    return metric


# tsradar metrics under bare names
FORECASTING_METRICS = {
    name: _make_metric(TSRADAR, name, core) for name, core in TSRADAR.metrics
}


def protocol_metrics(p: Protocol) -> list:
    """Metrics of a benchmark protocol, each named ``<protocol>_<metric>``."""
    return [_make_metric(p, f"{p.name}_{exposed}", core) for exposed, core in p.metrics]
