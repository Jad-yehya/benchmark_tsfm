"""Tests for missing-value interpolation of series."""

import numpy as np

from benchmark_utils.series import fill_missing


class TestFillMissing:
    def test_input_without_nan_is_unchanged(self):
        x = np.arange(6.0, dtype=np.float32).reshape(3, 2)
        out = fill_missing(x)
        assert np.array_equal(out, x)

    def test_internal_nan_is_interpolated(self):
        x = np.array([[0.0], [np.nan], [2.0]], dtype=np.float32)
        out = fill_missing(x)
        np.testing.assert_array_equal(out, np.array([[0.0], [1.0], [2.0]]))

    def test_leading_nan_clamps_to_first_value(self):
        x = np.array([[np.nan], [1.0], [3.0]], dtype=np.float32)
        out = fill_missing(x)
        np.testing.assert_array_equal(out, np.array([[1.0], [1.0], [3.0]]))

    def test_fully_nan_channel_is_zeroed(self):
        x = np.array([[1.0, np.nan], [2.0, np.nan]], dtype=np.float32)
        out = fill_missing(x)
        np.testing.assert_array_equal(out, np.array([[1.0, 0.0], [2.0, 0.0]]))

    def test_channels_are_imputed_independently(self):
        x = np.array([[0.0, 10.0], [1.0, np.nan], [2.0, 12.0]], dtype=np.float32)
        out = fill_missing(x)
        np.testing.assert_array_equal(
            out, np.array([[0.0, 10.0], [1.0, 11.0], [2.0, 12.0]])
        )

    def test_input_is_not_mutated(self):
        x = np.array([[0.0], [np.nan], [2.0]], dtype=np.float32)
        original = x.copy()
        fill_missing(x)
        np.testing.assert_array_equal(x, original)
