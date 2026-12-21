"""Bounded post-label coverage audit. Its reason masks are never model features."""

import argparse
import logging
import re
from collections import deque
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl

from dead_reckoning.config import load_config
from dead_reckoning.data.calendar import session_schedule
from dead_reckoning.data.history import HistoricalAccess, read_daily_history
from dead_reckoning.data.storage.parquet import atomic_json
from dead_reckoning.datasets.artifacts import connection, partition_path, read_artifact
from dead_reckoning.datasets.features import RAW_COLUMNS, daily_grid
from dead_reckoning.features.activity import reference_mean, reference_snapshot
from dead_reckoning.features.definitions import CATALOG
from dead_reckoning.features.intraday import minute_grid
from dead_reckoning.features.rolling import lag, prefix, rolling

log = logging.getLogger(__name__)
REASONS = (
    "present",
    "session_warmup",
    "current_data",
    "historical_data",
    "cohort_threshold",
    "other",
)
TIMES = ("00-15m", "15-30m", "30-60m", "60-120m", "120-240m", "240m-close")
LIQUIDITY = ("1-100", "101-250", "251-500")
XS = {
    "xs_ret15_percentile": "ret_15m",
    "xs_rv15_percentile": "rv_15m",
    "xs_rvol5_percentile": "relative_volume_tod_5m",
}
AGGREGATES = {"universe_ret15_mean", "universe_ret15_dispersion", "universe_positive_fraction"}


def warmup_minutes(name):
    if CATALOG[name]["group"] == "daily":
        return 0
    if name == "minute_coverage_60m":
        return 1  # The denominator is min(elapsed,60), not a full-window requirement.
    if name in XS:
        return warmup_minutes(XS[name])
    if name in AGGREGATES:
        return 15
    if name in {
        "acceleration_5_15",
        "signed_jump_15m",
        "range_position_15m",
        "atr_15m",
        "opening_range_position",
        "opening_range_breakout",
    }:
        return 15
    if name in {"ret15_vol_normalized", "volatility_ratio_5_60"}:
        return 60
    if name == "reversal_1_5":
        return 5
    if name in {"relative_volume_5_30", "trade_intensity_ratio_5_30"}:
        return 30
    match = re.search(r"_(\d+)m(?:_log)?$", name)
    if match:
        return int(match[1])
    if name in {
        "minutes_since_open",
        "minutes_until_close",
        "weekday",
        "history_session_fraction",
        "cross_section_coverage",
        "tod_reference_fraction",
    }:
        return 0
    return 1  # Remaining session/open/last-observation statistics need a completed bar.


def classify_nulls(frame, symbols, grid, history, references, options):
    """Attribute actual nulls with fixed precedence, without altering feature availability.

    Cohort coverage uses ALL eligible candidates. Label validity is applied only
    later when reporting. 'Other' means a complete-input zero denominator or the
    existing raw-price discontinuity mask, not an assumption that data is missing.
    """
    names = {s: i for i, s in enumerate(symbols)}
    rows = np.array([names[s] for s in frame["symbol"]])
    cuts = frame["decision_minute"].to_numpy().astype(int)
    n = frame.height
    take = lambda a: a[rows] if a.ndim == 1 else a[rows, cuts]  # noqa: E731
    valid = {
        "ohlc": grid["good"],
        "return": np.isfinite(grid["log_return"]),
        "volume": np.isfinite(grid["volume"]),
        "trades": np.isfinite(grid["trade_count"]),
        "vwap": np.isfinite(grid["volume"] * grid["vwap"]),
    }
    cached = {}

    def missing(kind, window):
        key = kind, window
        if key not in cached:
            cached[key] = take(rolling(valid[kind].astype(float), window) < window)
        return cached[key]

    def endpoint(window, benchmark=False):
        price = grid["price"]
        bad = ~np.isfinite(price) | ~np.isfinite(lag(price, window))
        return bad[names["SPY"], cuts] if benchmark else take(bad)

    def daily_missing(name):
        fields, count = ("close",), 1
        match = re.search(r"_(\d+)d$", name)
        if name.startswith(("prior_ret_", "daily_vol_")):
            fields, count = ("close", "open"), int(match[1]) + 1
        elif name == "daily_range_20d":
            fields, count = ("high", "low", "close"), 20
        elif name == "prior_price_deviation_20d":
            fields, count = ("close", "open"), 21
        elif name == "prior_volume_ratio_20d":
            fields, count = ("volume",), 20
        elif name == "prior_dollar_volume_log":
            fields = ("close", "volume")
        elif name == "prior_daily_open_gap":
            return take(
                ~np.isfinite(history["open"][:, -1]) | ~np.isfinite(history["close"][:, -2])
            )
        elif name == "prior_daily_open_close_ret":
            fields = ("open", "close")
        return take(
            np.logical_or.reduce([~np.isfinite(history[k][:, -count:]).all(axis=1) for k in fields])
        )

    hist_cache = {}

    def reference_missing(field):
        if field not in hist_cache:
            _, count = reference_mean(
                references,
                field,
                grid["price"].shape[1],
                grid["price"].shape,
                options.min_reference_sessions,
            )
            hist_cache[field] = take(count < options.min_reference_sessions)
        return hist_cache[field]

    price_bad = take(~np.isfinite(grid["price"]))
    open_bad = take(~np.isfinite(grid["open"][:, 0]))
    prior_bad = take(~np.isfinite(history["close"][:, -1]))
    coverage = take(prefix(grid["good"].astype(float))) / np.maximum(cuts, 1)
    results = {}
    for name in CATALOG:
        if name not in frame.columns:
            continue
        null = frame[name].is_null().to_numpy()
        current, historic, threshold = np.zeros((3, n), dtype=bool)
        group = CATALOG[name]["group"]
        w = warmup_minutes(name)
        if group == "daily":
            if name != "liquidity_rank_percentile":
                historic = daily_missing(name)
        elif name in XS or name in AGGREGATES:
            source = XS.get(name, "ret_15m")
            source_null = frame[source].is_null().to_numpy()
            eligible = frame.select(
                pl.col(source).is_not_null().sum().over("decision_timestamp_utc").alias("valid"),
                pl.len().over("decision_timestamp_utc").alias("total"),
            )
            failed = (
                (eligible["valid"] < 2)
                | (eligible["valid"] / eligible["total"] < options.cross_section_min_coverage)
            ).to_numpy()
            if name in XS:
                current = source_null & (results[source] == 2)
                historic = source_null & (results[source] == 3)
                threshold = ~source_null & failed
            else:
                threshold = failed
        elif group == "market":
            benchmark = name.startswith("spy_")
            if name == "spy_rv_30m":
                bad = rolling(valid["return"].astype(float), 30) < 30
                current = bad[names["SPY"], cuts]
            else:
                current = endpoint(w, True)
                if not benchmark:
                    current |= endpoint(w)
        elif group == "quality":
            if name == "minutes_since_last_bar":
                current = take(prefix(grid["good"].astype(float))) == 0
            elif name == "suspected_discontinuity":
                current, historic = open_bad, prior_bad
        elif group == "activity":
            if name.startswith("relative_dollar_volume_tod_"):
                current, historic = missing("vwap", w), reference_missing(f"dollar{w}")
            elif name.startswith("relative_volume_tod_"):
                current, historic = missing("volume", w), reference_missing(f"volume{w}")
            elif name == "relative_volatility_tod_15m":
                current, historic = missing("return", 15), reference_missing("rv15")
            elif name == "relative_volume_5_30":
                current = missing("volume", 30)
            elif name == "trade_intensity_ratio_5_30":
                current = missing("trades", 30)
            elif name == "average_trade_size_15m_log":
                current = missing("volume", 15) | missing("trades", 15)
            elif name == "illiquidity_15m":
                current = missing("vwap", 15) | endpoint(15)
            else:
                kind = (
                    "vwap"
                    if name.startswith("dollar_")
                    else "trades"
                    if name.startswith("trades_")
                    else "volume"
                )
                current = missing(kind, w)
        elif name.startswith("ret_") and name != "ret_session":
            current = endpoint(w)
        elif name in {
            "ret_session",
            "overnight_gap",
            "distance_previous_high",
            "distance_previous_low",
        }:
            current = open_bad | (price_bad if name != "overnight_gap" else False)
            if name != "ret_session":
                historic = prior_bad
                if name.startswith("distance_previous_"):
                    historic |= take(~np.isfinite(history[name.rsplit("_", 1)[1]][:, -1]))
        elif name == "acceleration_5_15":
            current = endpoint(5) | endpoint(15)
        elif name == "reversal_1_5":
            current = endpoint(1) | endpoint(5)
        elif name in {"ret15_vol_normalized", "volatility_ratio_5_60"}:
            current = missing("return", 60)
        elif name == "signed_jump_15m":
            current, historic = missing("return", 15), daily_missing("daily_vol_20d")
        elif name in {"opening_range_position", "opening_range_breakout"}:
            current = price_bad | take(~grid["good"][:, :15].all(axis=1))
        elif name.endswith("_session") or name.startswith("distance_session_"):
            current = coverage < options.session_min_coverage
            if name == "rv_session":
                current |= (
                    take(prefix(valid["return"].astype(float))) / np.maximum(cuts, 1)
                    < options.session_min_coverage
                )
            else:
                current |= price_bad
                if name == "vwap_deviation_session":
                    current |= (
                        take(prefix(valid["vwap"].astype(float))) / np.maximum(cuts, 1)
                        < options.session_min_coverage
                    )
        else:
            kind = (
                "return"
                if name.startswith("rv_") or name == "atr_15m"
                else "vwap"
                if name.startswith("vwap_")
                else "ohlc"
            )
            current = missing(kind, w)
            if kind != "return" or name == "atr_15m":
                current |= price_bad
        reason = np.zeros(n, dtype=np.uint8)
        reason[null] = 5
        reason[null & threshold] = 4
        reason[null & historic] = 3
        reason[null & current] = 2
        reason[null & (cuts < w)] = 1
        results[name] = reason
    return results


def audit(config, output):
    if (config.dataset.end - config.dataset.start).days > 32:
        raise ValueError("Coverage audit is limited to one development month")
    root, selection = config.data.root, config.assembly
    assembled, meta = read_artifact(root, "assembled", selection.output_id)
    schedule = session_schedule(config.dataset.start, config.dataset.end)
    source, _ = read_artifact(root, "candidates", selection.candidate_id)
    symbols = sorted(
        set().union(
            *[
                set(
                    pl.read_parquet(partition_path(source, s["session_date"]), columns=["symbol"])[
                        "symbol"
                    ]
                )
                for s in schedule
            ]
        )
        | {"SPY"}
    )
    warmup = max(21, config.features.reference_sessions)
    prior = session_schedule(
        schedule[0]["session_date"] - timedelta(days=warmup * 3 + 14), schedule[0]["session_date"]
    )[-warmup:]
    full = prior + schedule
    access = HistoricalAccess(
        root,
        full,
        {s["session_date"]: symbols for s in full},
        max_batch_rows=config.dataset.max_batch_rows,
        allow_missing_coverage=True,
    )
    names = selection.feature_columns
    totals = np.zeros((len(names), 18, len(REASONS)), dtype=np.int64)
    observations = np.zeros(18, dtype=np.int64)
    references = deque(maxlen=config.features.reference_sessions)
    index = {s["session_date"]: i for i, s in enumerate(full)}
    expiration = 0
    with connection(config, root) as db:
        daily, _ = read_daily_history(db, root, symbols, full[:-1], config.dataset.max_batch_rows)
        daily = daily_grid(daily, symbols, full)
        for session, bars in access.iter_sessions(db, columns=RAW_COLUMNS):
            day = session["session_date"]
            minutes = int((session["close"] - session["open"]).total_seconds() / 60)
            grid = minute_grid(bars, symbols, session["open"], minutes)
            if day >= schedule[0]["session_date"]:
                frame = pl.read_parquet(partition_path(assembled, day))
                i = index[day]
                reasons = classify_nulls(
                    frame,
                    symbols,
                    grid,
                    {k: v[:, i - 21 : i] for k, v in daily.items()},
                    references,
                    config.features,
                )
                valid = frame["label_primary__label_valid"].to_numpy()
                cuts = frame["decision_minute"].to_numpy()
                ranks = frame["universe_rank"].to_numpy()
                bins = np.searchsorted([15, 30, 60, 120, 240], cuts, side="right") * 3 + np.where(
                    ranks <= 100, 0, np.where(ranks <= 250, 1, 2)
                )
                observations += np.bincount(bins[valid], minlength=18)
                for j, name in enumerate(names):
                    for code in range(len(REASONS)):
                        totals[j, :, code] += np.bincount(
                            bins[valid & (reasons[name] == code)], minlength=18
                        )
                allowed_expire = valid & (frame["label_primary__outcome"].to_numpy() == "EXPIRE")
                assert np.array_equal(
                    frame["label_primary__expiration_return"].is_not_null().to_numpy(),
                    allowed_expire,
                )
                expiration += int(allowed_expire.sum())
                log.info("Coverage %s: %s valid primary labels", day, int(valid.sum()))
            references.append(reference_snapshot(grid))
    assert int(observations.sum()) == 661232
    rows = []
    for j, name in enumerate(names):
        for b in range(18):
            counts = totals[j, b]
            assert counts.sum() == observations[b]
            rows.append(
                {
                    "feature": name,
                    "group": CATALOG[name]["group"],
                    "time": TIMES[b // 3],
                    "liquidity": LIQUIDITY[b % 3],
                    "observations": int(observations[b]),
                    **{r: int(counts[k]) for k, r in enumerate(REASONS)},
                }
            )
    output.mkdir(parents=True, exist_ok=True)
    pl.from_dicts(rows).write_csv(output / "feature_coverage.csv")
    summary = {
        "valid_primary": int(observations.sum()),
        "expiration_target_nonnull": expiration,
        "reason_order": REASONS,
        "features": names,
        "time_bands": TIMES,
        "rank_bands": LIQUIDITY,
        "observations": observations.tolist(),
        "counts": totals.tolist(),
    }
    atomic_json(output / "coverage.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/features_v2.yaml"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    output = args.output or config.data.root / "research/feature_followup/january_2019_v2"
    logging.basicConfig(level=logging.INFO)
    audit(config, output)


if __name__ == "__main__":
    main()
