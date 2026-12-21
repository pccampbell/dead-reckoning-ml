"""Observed volume, VWAP and trade-count statistics; no inferred order flow."""

import numpy as np

from .rolling import divide, rolling


def reference_snapshot(grid):
    """Fixed-size per-session summaries, indexed by elapsed-session boundary."""
    values = {
        "volume5": rolling(grid["volume"], 5),
        "volume30": rolling(grid["volume"], 30),
        "rv15": np.sqrt(rolling(grid["log_return"] ** 2, 15)),
        "dollar5": rolling(grid["volume"] * grid["vwap"], 5),
        "dollar30": rolling(grid["volume"] * grid["vwap"], 30),
    }
    return {
        name: np.pad(value, ((0, 0), (0, 391 - value.shape[1])), constant_values=np.nan).astype(
            np.float32
        )
        for name, value in values.items()
    } | {"observed": grid["good"].any(axis=1)}


def reference_mean(references, name, width, shape, minimum):
    total, count = np.zeros(shape), np.zeros(shape)
    for reference in references:
        values = reference[name][:, :width]
        good = np.isfinite(values)
        total += np.where(good, values, 0)
        count += good
    return np.where(count >= minimum, divide(total, count), np.nan), count


def activity_features(grid, references, options, intraday):
    result = {}
    for name, values in (
        ("volume", grid["volume"]),
        ("dollar_volume", grid["volume"] * grid["vwap"]),
        ("trades", grid["trade_count"]),
    ):
        for w in (5, 30):
            result[f"{name}_{w}m_log"] = np.log1p(rolling(values, w))
    volume5, volume30 = rolling(grid["volume"], 5), rolling(grid["volume"], 30)
    result["relative_volume_5_30"] = divide(volume5, volume30 / 6)
    reference_count = None
    for w in (5, 30):
        current = volume5 if w == 5 else volume30
        typical, count = reference_mean(
            references,
            f"volume{w}",
            current.shape[1],
            current.shape,
            options.min_reference_sessions,
        )
        result[f"relative_volume_tod_{w}m"] = divide(current, typical)
        dollars = rolling(grid["volume"] * grid["vwap"], w)
        typical_dollars, _ = reference_mean(
            references,
            f"dollar{w}",
            dollars.shape[1],
            dollars.shape,
            options.min_reference_sessions,
        )
        result[f"relative_dollar_volume_tod_{w}m"] = divide(dollars, typical_dollars)
        if w == 5:
            reference_count = count
    result["average_trade_size_15m_log"] = np.log1p(
        divide(rolling(grid["volume"], 15), rolling(grid["trade_count"], 15))
    )
    result["trade_intensity_ratio_5_30"] = divide(
        rolling(grid["trade_count"], 5), rolling(grid["trade_count"], 30) / 6
    )
    result["illiquidity_15m"] = divide(
        abs(intraday["ret_15m"]) * 1_000_000, rolling(grid["volume"] * grid["vwap"], 15)
    )
    rv = intraday["rv_15m"]
    typical_rv, _ = reference_mean(
        references, "rv15", rv.shape[1], rv.shape, options.min_reference_sessions
    )
    result["relative_volatility_tod_15m"] = divide(rv, typical_rv)
    return result, reference_count
