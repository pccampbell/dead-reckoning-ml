"""Completed regular-session price behavior on a genuine elapsed-minute grid."""

import numpy as np
import polars as pl

from .rolling import divide, lag, prefix, rolling


def minute_grid(bars, symbols, opening, minutes):
    """Prepare raw arrays; reject duplicate/off-grid observations, never fill prices."""
    fields = ("open", "high", "low", "close", "volume", "trade_count", "vwap")
    grid = {name: np.full((len(symbols), minutes), np.nan) for name in fields}
    if bars.height:
        names = {symbol: i for i, symbol in enumerate(symbols)}
        rows = np.array([names[s] for s in bars["symbol"]])
        elapsed = bars["timestamp"].cast(pl.Int64).to_numpy()
        elapsed = elapsed - int(opening.timestamp() * 1_000_000)
        columns = elapsed // 60_000_000
        if np.any(elapsed % 60_000_000) or np.any(columns < 0) or np.any(columns >= minutes):
            raise ValueError("Minute data is outside its exact session grid")
        if len(np.unique(rows * minutes + columns)) != len(rows):
            raise ValueError("Duplicate raw minute keys")
        for field in fields:
            if field in bars.columns:
                grid[field][rows, columns] = bars[field].to_numpy()
    o, h, lo, c = (grid[k] for k in fields[:4])
    good = (
        np.isfinite(o + h + lo + c) & (lo > 0) & (lo <= np.minimum(o, c)) & (h >= np.maximum(o, c))
    )
    for field in fields[:4]:
        grid[field][~good] = np.nan
    for field in fields[4:]:
        values = grid[field]
        values[~good | ~np.isfinite(values) | (values < 0)] = np.nan
    grid["vwap"][grid["vwap"] <= 0] = np.nan
    # Boundary zero is the actual opening print, usable only at later decisions.
    price = np.concatenate((o[:, :1], c), axis=1)
    minute_return = divide(c, price[:, :-1])
    grid["log_return"] = np.log(
        minute_return, where=minute_return > 0, out=np.full_like(minute_return, np.nan)
    )
    grid["price"] = price
    grid["good"] = good
    return grid


def intraday_features(grid, previous, options):
    price, good = grid["price"], grid["good"]
    _, minutes = good.shape
    cutoff = np.arange(minutes + 1)[None, :]
    result = {}
    for w in (1, 5, 15, 30, 60):
        result[f"ret_{w}m"] = divide(price, lag(price, w)) - 1
    result["ret_session"] = divide(price, grid["open"][:, :1]) - 1
    result["acceleration_5_15"] = result["ret_5m"] - result["ret_15m"] / 3
    result["reversal_1_5"] = result["ret_1m"] - result["ret_5m"] / 5
    for w in (5, 15, 30, 60):
        result[f"rv_{w}m"] = np.sqrt(rolling(grid["log_return"] ** 2, w))
    result["ret15_vol_normalized"] = divide(result["ret_15m"], result["rv_60m"] * np.sqrt(15 / 60))
    # Positive max wins an exact tie, providing a deterministic signed jump.
    high_jump = rolling(grid["log_return"], 15, "max")
    low_jump = rolling(grid["log_return"], 15, "min")
    result["signed_jump_15m"] = divide(
        np.where(high_jump >= -low_jump, high_jump, low_jump),
        previous["daily_vol20"][:, None] / np.sqrt(390),
    )
    for w in (15, 60):
        high, low = rolling(grid["high"], w, "max"), rolling(grid["low"], w, "min")
        result[f"range_{w}m"] = divide(high - low, price)
        result[f"vwap_deviation_{w}m"] = (
            divide(
                price, divide(rolling(grid["vwap"] * grid["volume"], w), rolling(grid["volume"], w))
            )
            - 1
        )
        result[f"sma_deviation_{w}m"] = divide(price, rolling(grid["close"], w) / w) - 1
        if w == 15:
            result["range_position_15m"] = divide(price - low, high - low)
    true_range = np.maximum(
        grid["high"] - grid["low"],
        np.maximum(abs(grid["high"] - price[:, :-1]), abs(grid["low"] - price[:, :-1])),
    )
    result["atr_15m"] = divide(rolling(true_range, 15) / 15, price)
    coverage = divide(prefix(good.astype(float)), cutoff)
    usable = coverage >= options.session_min_coverage
    session_high, session_low = prefix(grid["high"], "max"), prefix(grid["low"], "min")
    result["rv_session"] = np.where(
        usable
        & (
            divide(prefix(np.isfinite(grid["log_return"]).astype(float)), cutoff)
            >= options.session_min_coverage
        ),
        np.sqrt(prefix(grid["log_return"] ** 2)),
        np.nan,
    )
    result["range_session"] = np.where(usable, divide(session_high - session_low, price), np.nan)
    for name, level in (("high", session_high), ("low", session_low)):
        result[f"distance_session_{name}"] = np.where(usable, divide(price, level) - 1, np.nan)
    vwap_count = prefix(np.isfinite(grid["vwap"] * grid["volume"]).astype(float))
    vwap = divide(
        prefix(grid["vwap"] * grid["volume"]),
        prefix(np.where(np.isfinite(grid["vwap"]), grid["volume"], np.nan)),
    )
    result["vwap_deviation_session"] = np.where(
        usable & (divide(vwap_count, cutoff) >= options.session_min_coverage),
        divide(price, vwap) - 1,
        np.nan,
    )
    result["range_position_session"] = np.where(
        usable, divide(price - session_low, session_high - session_low), np.nan
    )
    result["volatility_ratio_5_60"] = divide(result["rv_5m"], result["rv_60m"]) * np.sqrt(12)
    opening_gap = divide(grid["open"][:, 0], previous["close"]) - 1
    discontinuity = abs(opening_gap) > options.discontinuity_threshold
    clean_gap = np.where(discontinuity, np.nan, opening_gap)
    result["overnight_gap"] = np.broadcast_to(clean_gap[:, None], price.shape).copy()
    for name in ("high", "low"):
        result[f"distance_previous_{name}"] = np.where(
            discontinuity[:, None], np.nan, divide(price, previous[name][:, None]) - 1
        )
    opening_high = rolling(grid["high"], 15, "max")[:, 15:16]
    opening_low = rolling(grid["low"], 15, "min")[:, 15:16]
    result["opening_range_position"] = np.where(
        cutoff >= 15, divide(price - opening_low, opening_high - opening_low), np.nan
    )
    result["opening_range_breakout"] = np.where(
        cutoff >= 15,
        divide(np.maximum(price - opening_high, 0) + np.minimum(price - opening_low, 0), price),
        np.nan,
    )
    for values in result.values():
        values[:, 0] = np.nan
    suspected = np.where(np.isfinite(opening_gap), discontinuity.astype(float), np.nan)
    return result, coverage, suspected
