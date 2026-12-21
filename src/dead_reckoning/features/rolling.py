"""Elapsed-minute array operations. Missing intervals remain missing slots."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def divide(numerator, denominator):
    numerator, denominator = np.broadcast_arrays(numerator, denominator)
    result = np.full(numerator.shape, np.nan, dtype=float)
    valid = np.isfinite(numerator) & np.isfinite(denominator) & (denominator != 0)
    np.divide(numerator, denominator, out=result, where=valid)
    return result


def lag(values, periods):
    result = np.full_like(values, np.nan, dtype=float)
    result[:, periods:] = values[:, :-periods]
    return result


def rolling(values, window, operation="sum"):
    """At boundary c, aggregate exactly [c-window,c); require every slot."""
    result = np.full((values.shape[0], values.shape[1] + 1), np.nan)
    if window > values.shape[1]:
        return result
    views = sliding_window_view(values, window, axis=1)
    if operation == "sum":
        finite = np.isfinite(values)
        sums = np.pad(np.cumsum(np.where(finite, values, 0), axis=1), ((0, 0), (1, 0)))
        counts = np.pad(np.cumsum(finite, axis=1), ((0, 0), (1, 0)))
        result[:, window:] = np.where(
            counts[:, window:] - counts[:, :-window] == window,
            sums[:, window:] - sums[:, :-window],
            np.nan,
        )
    else:
        function = {"max": np.max, "min": np.min}[operation]
        result[:, window:] = function(views, axis=-1)
    return result


def prefix(values, operation="sum"):
    finite = np.isfinite(values)
    if operation == "sum":
        result = np.cumsum(np.where(finite, values, 0), axis=1)
    else:
        function, initial = (np.maximum, -np.inf) if operation == "max" else (np.minimum, np.inf)
        result = function.accumulate(np.where(finite, values, initial), axis=1)
        result[~np.isfinite(result)] = np.nan
    return np.pad(result, ((0, 0), (1, 0)), constant_values=np.nan)
