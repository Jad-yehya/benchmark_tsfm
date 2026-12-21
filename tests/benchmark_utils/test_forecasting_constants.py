"""Conversion tests for the shared frequency / seasonality tables."""

import pytest

from benchmark_utils.forecasting_constants import (
    from_aeon,
    from_pandas,
    gluonts_seasonality,
    safe_freq,
)


@pytest.mark.parametrize(
    "alias, expected",
    [
        # gluonts DEFAULT_SEASONALITIES: differs from _BASE on D, W and S
        ("H", 24),
        ("D", 1),
        ("W", 1),
        ("W-SUN", 1),
        ("M", 12),
        ("Q", 4),
        ("Y", 1),
        ("T", 1440),
        ("S", 3600),
        # multipliers divide the seasonality, non-exact division → 1
        ("5T", 288),
        ("10T", 144),
        ("15T", 96),
        ("20T", 72),
        ("30T", 48),
        ("6H", 4),
        ("7T", 1),
        ("10S", 360),
        ("45T", 32),
        ("B", 5),
    ],
)
def test_gluonts_seasonality(alias, expected):
    assert gluonts_seasonality(alias) == expected


@pytest.mark.parametrize(
    "alias, expected",
    [
        ("H", ("H", 24, 24)),
        ("D", ("D", 7, 14)),
        ("W-SUN", ("W-SUN", 52, 13)),
        ("QS-OCT", ("QS-OCT", 4, 8)),
        ("YE", ("YE", 1, 6)),
        # Multipliers scale the seasonality; freq keeps the true step.
        ("5T", ("5T", 288, 60)),
        ("15T", ("15T", 96, 60)),
        ("30T", ("30T", 48, 60)),
        ("15min", ("15min", 96, 60)),
        ("6H", ("6H", 4, 24)),
        ("10S", ("10S", 1, 60)),
        # Unknown or empty aliases fall back to daily.
        ("", ("D", 7, 14)),
        ("??", ("D", 7, 14)),
    ],
)
def test_from_pandas(alias, expected):
    assert from_pandas(alias) == expected


@pytest.mark.parametrize(
    "word, expected",
    [
        ("yearly", ("Y", 1, 6)),
        ("monthly", ("M", 12, 12)),
        ("hourly", ("H", 24, 24)),
        # Sub-hourly aeon words resolve through multiplied aliases.
        ("half_hourly", ("30T", 48, 60)),
        ("10_minutes", ("10T", 144, 60)),
        ("4_seconds", ("4S", 1, 60)),
        ("unknown_word", ("D", 7, 14)),
    ],
)
def test_from_aeon(word, expected):
    assert from_aeon(word) == expected


@pytest.mark.parametrize(
    "alias, expected",
    [
        ("A-DEC", "YE-DEC"),
        ("Y", "YE"),
        ("Q", "QE"),
        ("M", "ME"),
        ("H", "h"),
        ("6H", "6h"),
        ("5T", "5min"),
        ("4S", "4s"),
        ("W-SUN", "W-SUN"),
        ("D", "D"),
        ("QS-OCT", "QS-OCT"),
        (None, "h"),
    ],
)
def test_safe_freq_normalizes_legacy_aliases(alias, expected):
    assert safe_freq(alias) == expected


def test_safe_freq_warns_on_unusable_alias():
    with pytest.warns(UserWarning, match="freq"):
        assert safe_freq("not-a-freq") == "h"
