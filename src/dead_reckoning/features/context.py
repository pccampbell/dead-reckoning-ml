"""Contemporaneous eligible-universe statistics and independently observed SPY context."""

import numpy as np

from .rolling import divide, prefix


def market_features(intraday, activity, membership, spy, minimum):
    shape = membership.shape
    result = {}
    for name, source in (
        ("spy_ret_5m", "ret_5m"),
        ("spy_ret_30m", "ret_30m"),
        ("spy_rv_30m", "rv_30m"),
    ):
        result[name] = np.broadcast_to(intraday[source][spy : spy + 1], shape).copy()
    result["relative_ret_5m"] = intraday["ret_5m"] - result["spy_ret_5m"]
    result["relative_ret_30m"] = intraday["ret_30m"] - result["spy_ret_30m"]
    for name in (
        "xs_ret15_percentile",
        "xs_rv15_percentile",
        "xs_rvol5_percentile",
        "universe_ret15_mean",
        "universe_ret15_dispersion",
        "universe_positive_fraction",
    ):
        result[name] = np.full(shape, np.nan)
    coverage = np.full(shape, np.nan)
    for c in np.flatnonzero(membership.any(axis=0)):
        members = np.flatnonzero(membership[:, c])
        returns = intraday["ret_15m"][members, c]
        valid = np.isfinite(returns)
        coverage[:, c] = valid.sum() / len(members)
        if valid.sum() >= 2 and valid.mean() >= minimum:
            result["universe_ret15_mean"][:, c] = returns[valid].mean()
            result["universe_ret15_dispersion"][:, c] = returns[valid].std(ddof=0)
            result["universe_positive_fraction"][:, c] = (returns[valid] > 0).mean()
        for name, source in (
            ("xs_ret15_percentile", intraday["ret_15m"]),
            ("xs_rv15_percentile", intraday["rv_15m"]),
            ("xs_rvol5_percentile", activity["relative_volume_tod_5m"]),
        ):
            values = source[members, c]
            good = np.isfinite(values)
            count = good.sum()
            if count < 2 or count / len(members) < minimum:
                continue
            _, inverse, counts = np.unique(values[good], return_inverse=True, return_counts=True)
            ranks = np.cumsum(counts) - (counts + 1) / 2
            result[name][members[good], c] = ranks[inverse] / (count - 1)
    return result, coverage


def quality_features(
    grid, references, reference_count, session, discontinuity, xs_coverage, options
):
    shape = grid["price"].shape
    cutoff = np.broadcast_to(np.arange(shape[1])[None, :], shape)
    count = prefix(grid["good"].astype(float))
    count[:, 0] = 0
    old = np.maximum(cutoff - 60, 0)
    recent_count = count - np.take_along_axis(count, old, axis=1)
    observed = np.where(grid["good"], np.arange(shape[1] - 1)[None, :], -1)
    latest = np.pad(np.maximum.accumulate(observed, axis=1), ((0, 0), (1, 0)), constant_values=-1)
    previous_sessions = sum((r["observed"].astype(float) for r in references), np.zeros(shape[0]))
    return {
        "minutes_since_open": cutoff.astype(float),
        "minutes_until_close": (shape[1] - 1 - cutoff).astype(float),
        "weekday": np.full(shape, session["session_date"].weekday(), dtype=float),
        "minute_coverage_60m": divide(recent_count, np.minimum(cutoff, 60)),
        "minutes_since_last_bar": np.where(latest >= 0, cutoff - latest - 1, np.nan),
        "history_session_fraction": np.broadcast_to(
            previous_sessions[:, None] / options.reference_sessions, shape
        ).copy(),
        "suspected_discontinuity": np.where(
            cutoff > 0, np.broadcast_to(discontinuity[:, None].astype(float), shape), np.nan
        ),
        "cross_section_coverage": xs_coverage,
        "tod_reference_fraction": reference_count / options.reference_sessions,
    }
