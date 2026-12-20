"""Missing-value helpers for ``(T, C)`` series."""

import numpy as np


def fill_missing(x: np.ndarray) -> np.ndarray:
    """Linearly interpolate NaN values along time, per channel.

    NaN at the edges clamps to the nearest observed value and an all-NaN
    channel becomes 0. The input is not modified.
    """
    x = np.array(x, dtype=np.float32, copy=True)
    t = np.arange(x.shape[0])
    for c in range(x.shape[1]):
        s = x[:, c]
        valid = np.flatnonzero(~np.isnan(s))
        if len(valid) < len(t):
            s[:] = np.interp(t, valid, s[valid]) if len(valid) else 0.0
    return x
