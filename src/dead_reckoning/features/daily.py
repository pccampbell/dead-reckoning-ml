"""Strictly prior completed-session context; raw-price jumps are flagged, not adjusted."""

import numpy as np

from .rolling import divide


def daily_features(history, threshold):
    """Input arrays contain 21 exact scheduled sessions, ending strictly before today."""
    close, opening, high, low, volume = (
        history[k] for k in ("close", "open", "high", "low", "volume")
    )
    changes = divide(close[:, 1:], close[:, :-1]) - 1
    gaps = divide(opening[:, 1:], close[:, :-1]) - 1
    changes[(abs(changes) > threshold) | (abs(gaps) > threshold)] = np.nan
    result = {}
    for w in (1, 5, 20):
        result[f"prior_ret_{w}d"] = np.where(
            np.isfinite(changes[:, -w:]).all(axis=1),
            divide(close[:, -1], close[:, -w - 1]) - 1,
            np.nan,
        )
    log_returns = np.log1p(changes)
    for w in (5, 20):
        result[f"daily_vol_{w}d"] = np.std(log_returns[:, -w:], axis=1, ddof=1)
    result["daily_range_20d"] = np.mean(
        divide(high[:, -20:] - low[:, -20:], close[:, -20:]), axis=1
    )
    result["prior_dollar_volume_log"] = np.log1p(close[:, -1] * volume[:, -1])
    result["prior_price_deviation_20d"] = np.where(
        np.isfinite(changes).all(axis=1),
        divide(close[:, -1], np.mean(close[:, -20:], axis=1)) - 1,
        np.nan,
    )
    result["prior_volume_ratio_20d"] = divide(volume[:, -1], np.mean(volume[:, -20:], axis=1))
    result["prior_daily_open_gap"] = np.where(abs(gaps[:, -1]) <= threshold, gaps[:, -1], np.nan)
    result["prior_daily_open_close_ret"] = divide(close[:, -1], opening[:, -1]) - 1
    result["prior_daily_open_close_ret"][abs(result["prior_daily_open_close_ret"]) > threshold] = (
        np.nan
    )
    previous = {k: history[k][:, -1] for k in ("close", "high", "low")}
    previous["daily_vol20"] = result["daily_vol_20d"]
    return result, previous
