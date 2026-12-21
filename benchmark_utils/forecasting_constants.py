"""Shared forecasting constants: frequency / seasonality tables, metrics
and the canonical quantile levels.

Two sources name frequencies differently:
  - aeon (used by Monash) uses words: "yearly", "weekly", "minutely", ...
  - GIFT-Eval (and pandas) use offset aliases: "Y", "W-SUN", "5T", ...

This module exposes a single canonical (freq, seasonality) lookup keyed on
the canonical pandas-style base alias (e.g. "Y", "W", "D"), plus two
adapters that normalize each source onto that canonical key.
"""

import re
import warnings

from pandas.tseries.frequencies import to_offset

# Metrics reported by every forecasting dataset (names from
# benchmark_utils.metrics.ALL_METRICS).
FORECASTING_METRICS = (
    "mae", "mse", "rmse", "mase", "smape",
    "crps", "wql", "mcis", "pinball", "skill_score_ratio",
)

# Quantile levels the GIFT-Eval evaluator scores on; solvers whose native
# fan is wider slice their output to this tuple, so band metrics stay
# comparable across solvers and with the leaderboard.
CANONICAL_QUANTILE_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

# Canonical base alias → (display_freq, MASE seasonality, default forecast horizon)
_BASE = {
    "Y": ("Y",   1,  6),
    "Q": ("Q",   4,  8),
    "M": ("M",  12, 12),
    "W": ("W",  52, 13),
    "D": ("D",   7, 14),
    "B": ("B",   5, 20),  # business days (week = 5 steps)
    "H": ("H",  24, 24),
    "T": ("T", 1440, 60),   # minutes
    "S": ("S",   1, 60),
}

# aeon's spelled-out names → pandas offset alias. Sub-hourly words map to
# multiplied aliases so the seasonality accounts for the step size.
_AEON_TO_ALIAS = {
    "yearly":      "Y",
    "quarterly":   "Q",
    "monthly":     "M",
    "weekly":      "W",
    "daily":       "D",
    "hourly":      "H",
    "half_hourly": "30T",
    "minutely":    "T",
    "10_minutes":  "10T",
    "seconds":     "S",
    "4_seconds":   "4S",
}


def from_aeon(freq_word: str) -> tuple[str, int, int]:
    """Look up (freq, seasonality, default_horizon) from an aeon freq word.

    Unknown words default to daily.
    """
    return from_pandas(_AEON_TO_ALIAS.get(freq_word, "D"))


# Pandas offset aliases: capture the leading multiplier and the unit,
# ignoring any anchor suffix (e.g. "5T" → (5, "T"), "W-SUN" → (1, "W")).
_PANDAS_ALIAS_RE = re.compile(r"^(\d*)([A-Za-z]+)")
_NORMALIZE_BASE = {
    # Newer pandas spellings → legacy single-letter aliases used in _BASE.
    "YE": "Y", "YS": "Y", "A": "Y", "AS": "Y",
    "QE": "Q", "QS": "Q",
    "ME": "M", "MS": "M",
    "min": "T", "MIN": "T",
}


def from_pandas(freq_alias: str) -> tuple[str, int, int]:
    """Look up (freq, seasonality, default_horizon) from a pandas freq alias.

    Anchors ("W-SUN", "QS-OCT") are stripped before lookup. A multiplier
    scales the step size, so the seasonality is divided by it: at "15T"
    one day is 1440/15 = 96 steps, not 1440. The original alias is
    returned as freq so calendar-building consumers (``pd.date_range``)
    keep the true sampling rate. Unknown aliases default to daily.
    """
    if not freq_alias:
        return _BASE["D"]
    m = _PANDAS_ALIAS_RE.match(freq_alias.split("-", 1)[0])
    if not m:
        return _BASE["D"]
    mult = int(m.group(1)) if m.group(1) else 1
    base = _NORMALIZE_BASE.get(m.group(2), m.group(2)[:1].upper())
    if base not in _BASE:
        return _BASE["D"]
    _, seasonality, default_h = _BASE[base]
    return freq_alias, max(1, seasonality // max(mult, 1)), default_h


# Pre-2.2 pandas aliases, rejected by pandas 3.
_LEGACY_FREQ = {
    "A": "YE", "Y": "YE", "AS": "YS", "Q": "QE", "M": "ME",
    "H": "h", "T": "min", "S": "s", "L": "ms", "U": "us", "N": "ns",
    "BM": "BME", "BQ": "BQE", "BY": "BYE", "BA": "BYE", "BAS": "BYS",
}  # fmt: skip
_FREQ_RE = re.compile(r"^(\d*)([A-Za-z]+)(-\w+)?$")


def _modern_freq(freq):
    """``freq`` with a legacy base alias mapped to its current spelling."""
    if m := _FREQ_RE.match(freq):
        mult, base, anchor = m.groups()
        freq = f"{mult}{_LEGACY_FREQ.get(base, base)}{anchor or ''}"
    return freq


# autogluon ``get_seasonality`` table, per pandas base alias.
_AUTOGLUON_SEASONALITIES = {
    "Y": 1, "Q": 4, "M": 12, "SM": 24, "W": 1, "D": 7, "B": 5,
    "h": 24, "min": 1440, "s": 1, "ms": 1, "us": 1, "ns": 1,
}  # fmt: skip


def autogluon_seasonality(freq_alias: str) -> int:
    """autogluon's ``get_seasonality``: the table value over the multiplier,
    1 if the division is not exact or the alias unknown."""
    offset = to_offset(_modern_freq(freq_alias))
    # Drop the anchor and the start/end suffix: QS-OCT, ME, YE-DEC, ...
    alias = offset.name.split("-")[0].rstrip("ESe")
    alias = {"BM": "M"}.get(alias, alias)
    seasonality, remainder = divmod(_AUTOGLUON_SEASONALITIES.get(alias, 1), offset.n)
    return seasonality if not remainder else 1


# gluonts 0.15.1 ``DEFAULT_SEASONALITIES``, per pandas >= 2.2 offset name.
_GLUONTS_SEASONALITIES = {
    "s": 3600, "min": 1440, "h": 24, "D": 1, "W": 1, "ME": 12, "B": 5, "QE": 4,
}  # fmt: skip


def gluonts_seasonality(freq: str) -> int:
    """gluonts 0.15.1 ``get_seasonality``: the MASE lag of GIFT-Eval and TIME.

    The table value over the multiplier ("15T" -> 96), 1 if the division is
    not exact or the unit unknown (e.g. yearly). Raises on unparseable aliases.
    """
    offset = to_offset(_modern_freq(freq))
    # gluonts' norm_freq_str: drop the anchor, start-anchored -> end ("MS" -> "ME").
    name = offset.name.split("-")[0]
    if len(name) >= 2 and name.endswith("S"):
        name = name[:-1] + "E"
    seasonality, remainder = divmod(_GLUONTS_SEASONALITIES.get(name, 1), offset.n)
    return 1 if remainder else seasonality


def safe_freq(freq):
    """Return a pandas-usable frequency alias, defaulting to hourly.

    Used to synthesize a regular index for models that need timestamps, as
    ForecastInput carries none. Legacy aliases are mapped to
    their current spelling, and an unusable alias falls back with a warning.
    """
    if not freq:
        return "h"
    freq = _modern_freq(freq)
    try:
        to_offset(freq)
    except (ValueError, TypeError):
        warnings.warn(f"Unusable freq {freq!r}, synthesizing hourly timestamps.")
        freq = "h"
    return freq
