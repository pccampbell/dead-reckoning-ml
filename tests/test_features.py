"""Numerical, point-in-time, historical-access and exact-join regression checks."""

from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from dead_reckoning.config import CandidateConfig, FeatureConfig
from dead_reckoning.datasets.assembly import assemble_frames
from dead_reckoning.datasets.candidates import make_candidates
from dead_reckoning.datasets.features import calculate_session
from dead_reckoning.features.activity import reference_mean, reference_snapshot
from dead_reckoning.features.definitions import CATALOG
from dead_reckoning.features.intraday import minute_grid


@pytest.fixture
def snapshot():
    session = {
        "session_date": date(2019, 11, 29),
        "open": datetime(2019, 11, 29, 14, 30, tzinfo=UTC),
        "close": datetime(2019, 11, 29, 18, tzinfo=UTC),
    }
    symbols = ["AAA", "BBB", "SPY"]
    bars = pl.from_dicts(
        [
            {
                "symbol": s,
                "timestamp": session["open"] + timedelta(minutes=k),
                "open": 100 + (k + 1) * slope - 0.005,
                "high": 100 + (k + 1) * slope + 0.01,
                "low": 100 + (k + 1) * slope - 0.01,
                "close": 100 + (k + 1) * slope,
                "volume": 100.0 + k,
                "trade_count": 10 + k,
                "vwap": 100 + (k + 1) * slope - 0.0025,
            }
            for s, slope in zip(symbols, [0.01, -0.005, 0.002], strict=True)
            for k in range(210)
        ]
    )
    members = pl.DataFrame(
        {
            "symbol": symbols[:2],
            "liquidity_rank": [1, 2],
            "trailing_median_dollar_volume": [1e7, 1e6],
            "feature_date": [date(2019, 11, 27)] * 2,
        }
    )
    candidates = make_candidates(members, session, CandidateConfig(universe_size=2))
    close = np.broadcast_to(95 + np.arange(21) * 0.2, (3, 21)).copy()
    history = {
        "close": close,
        "open": close - 0.1,
        "high": close + 0.2,
        "low": close - 0.2,
        "volume": np.full_like(close, 1000),
    }
    grid = minute_grid(bars, symbols, session["open"], 210)
    references = [reference_snapshot(grid) for _ in range(20)]
    return bars, symbols, session, candidates, history, references, FeatureConfig()


def at(frame, minute, symbol="AAA"):
    return frame.filter(
        (pl.col("symbol") == symbol)
        & (pl.col("decision_timestamp_utc").dt.minute() == (30 + minute) % 60)
        & (pl.col("decision_timestamp_utc").dt.hour() == 14 + (30 + minute) // 60)
    ).row(0, named=True)


def test_representative_formulae_and_early_close(snapshot):
    frames, _ = calculate_session(*snapshot)
    row = at(frames["intraday"], 60)
    assert row["ret_5m"] == pytest.approx(100.6 / 100.55 - 1)
    closes = 100 + np.arange(1, 211) * 0.01
    expected_rv = np.sqrt(np.sum(np.log(closes[55:60] / closes[54:59]) ** 2))
    assert row["rv_5m"] == pytest.approx(expected_rv)
    raw = snapshot[0].filter(pl.col("symbol") == "AAA").slice(45, 15)
    vwap = (raw["vwap"] * raw["volume"]).sum() / raw["volume"].sum()
    assert row["vwap_deviation_15m"] == pytest.approx(100.6 / vwap - 1)
    assert at(frames["activity"], 60)["relative_volume_tod_5m"] == pytest.approx(1)
    assert at(frames["daily"], 60)["prior_ret_5d"] == pytest.approx(99 / 98 - 1)
    assert at(frames["quality"], 205)["minutes_until_close"] == 5
    assert at(frames["intraday"], 0)["ret_session"] is None
    assert at(frames["intraday"], 5)["opening_range_position"] is None
    assert at(frames["intraday"], 15)["opening_range_position"] is not None
    assert at(frames["market"], 60)["xs_ret15_percentile"] == 1
    assert at(frames["market"], 60, "BBB")["xs_ret15_percentile"] == 0
    assert sum(len(f.columns) - 3 for f in frames.values()) == len(CATALOG) == 81


@pytest.mark.parametrize("minute", [0, 5, 15, 60])
def test_modifying_decision_bar_and_all_future_prices_changes_no_features(snapshot, minute):
    bars, symbols, session, candidates, history, references, options = snapshot
    cutoff = session["open"] + timedelta(minutes=minute)
    original, _ = calculate_session(*snapshot)
    changed = bars.with_columns(
        [
            pl.when(pl.col("timestamp") >= cutoff)
            .then(pl.col(k) * 10)
            .otherwise(pl.col(k))
            .alias(k)
            for k in ("open", "high", "low", "close", "vwap", "volume")
        ]
    )
    modified, _ = calculate_session(
        changed, symbols, session, candidates, history, references, options
    )
    for group in original:
        assert (
            original[group]
            .filter(pl.col("decision_timestamp_utc") <= cutoff)
            .equals(modified[group].filter(pl.col("decision_timestamp_utc") <= cutoff))
        )


def test_gaps_do_not_compress_windows_and_age_uses_genuine_bars(snapshot):
    bars, symbols, session, candidates, history, references, options = snapshot
    missing = session["open"] + timedelta(minutes=54)
    bars = bars.filter(~((pl.col("symbol") == "AAA") & (pl.col("timestamp") == missing)))
    frames, _ = calculate_session(bars, symbols, session, candidates, history, references, options)
    row = at(frames["intraday"], 60)
    assert row["ret_5m"] is None  # Exact baseline missing, even though other bars exist.
    assert row["ret_15m"] is not None  # Endpoint return explicitly tolerates interior gaps.
    assert row["rv_15m"] is None
    assert at(frames["quality"], 60)["minute_coverage_60m"] == pytest.approx(59 / 60)
    bars = bars.filter(
        ~(
            (pl.col("symbol") == "AAA")
            & (pl.col("timestamp") == session["open"] + timedelta(minutes=59))
        )
    )
    frames, _ = calculate_session(bars, symbols, session, candidates, history, references, options)
    assert at(frames["intraday"], 60)["ret_15m"] is None
    assert at(frames["quality"], 60)["minutes_since_last_bar"] == 1
    assert at(frames["market"], 60)["universe_ret15_mean"] is None  # 50% < required 80%.


def test_missing_history_and_suspected_corporate_actions(snapshot):
    bars, symbols, session, candidates, history, references, options = snapshot
    absent = {k: np.full_like(v, np.nan) for k, v in history.items()}
    frames, _ = calculate_session(bars, symbols, session, candidates, absent, [], options)
    assert at(frames["daily"], 60)["daily_vol_20d"] is None
    assert at(frames["activity"], 60)["relative_volume_tod_5m"] is None
    assert at(frames["quality"], 60)["history_session_fraction"] == 0
    assert at(frames["quality"], 60)["suspected_discontinuity"] is None
    split = {k: v.copy() for k, v in history.items()}
    for k in ("open", "high", "low", "close"):
        split[k][:, -1] /= 2
    frames, _ = calculate_session(bars, symbols, session, candidates, split, references, options)
    assert at(frames["quality"], 60)["suspected_discontinuity"] == 1
    assert at(frames["intraday"], 60)["overnight_gap"] is None
    assert at(frames["intraday"], 60)["distance_previous_high"] is None
    assert at(frames["daily"], 60)["prior_ret_5d"] is None
    assert at(frames["daily"], 60)["daily_vol_20d"] is None


def test_exact_assembly_and_leakage_allowlist(snapshot):
    frames, _ = calculate_session(*snapshot)
    candidates = snapshot[3]
    labels = candidates.select("symbol", "decision_timestamp_utc", "session_date").with_columns(
        pl.lit(None, dtype=pl.Float32).alias("realized_trade_return"),
        pl.lit(False).alias("label_valid"),
        pl.lit(4).alias("missing_minutes"),
    )
    result, roles = assemble_frames(candidates, frames, {"primary": labels}, ["ret_5m", "rv_15m"])
    assert result.height == candidates.height
    assert result["label_primary__realized_trade_return"].null_count() == result.height
    assert roles["features"] == ["ret_5m", "rv_15m"]
    assert "label_primary__missing_minutes" in roles["diagnostics"]
    assert "label_primary__realized_trade_return" in roles["targets"]
    with pytest.raises(ValueError, match="allowlist"):
        assemble_frames(candidates, frames, {"primary": labels}, ["missing_minutes"])
    with pytest.raises(ValueError, match="Duplicate"):
        assemble_frames(
            candidates,
            {"intraday": pl.concat([frames["intraday"], frames["intraday"].head(1)])},
            {},
            ["ret_5m"],
        )
    with pytest.raises(ValueError, match="coverage"):
        assemble_frames(candidates, {"intraday": frames["intraday"].slice(1)}, {}, ["ret_5m"])


def test_duplicates_and_off_grid_raw_observations_fail(snapshot):
    bars, symbols, session, *_ = snapshot
    with pytest.raises(ValueError, match="Duplicate raw"):
        minute_grid(pl.concat([bars, bars.head(1)]), symbols, session["open"], 210)
    with pytest.raises(ValueError, match="exact session grid"):
        minute_grid(
            bars.with_columns(pl.col("timestamp") + pl.duration(seconds=1)),
            symbols,
            session["open"],
            210,
        )


def test_early_close_references_do_not_supply_later_time_of_day_windows(snapshot):
    for field in ("volume5", "dollar5", "dollar30"):
        mean, count = reference_mean(snapshot[5], field, 391, (3, 391), 5)
        assert np.isfinite(mean[:, 200]).all()
        assert np.isnan(mean[:, 300]).all()
        assert (count[:, 300] == 0).all()


def test_a_missing_prior_session_does_not_compress_daily_return_windows(snapshot):
    bars, symbols, session, candidates, history, references, options = snapshot
    history = {k: v.copy() for k, v in history.items()}
    for value in history.values():
        value[:, 18] = np.nan
    frames, _ = calculate_session(bars, symbols, session, candidates, history, references, options)
    row = at(frames["daily"], 60)
    assert row["prior_ret_1d"] is not None
    assert row["prior_ret_5d"] is None
    assert row["daily_vol_20d"] is None


def test_relative_dollar_volume_uses_genuine_vwap_and_prior_notional(snapshot):
    bars, symbols, session, candidates, history, references, options = snapshot
    doubled = bars.with_columns([pl.col(k) * 2 for k in ("open", "high", "low", "close", "vwap")])
    frames, _ = calculate_session(
        doubled, symbols, session, candidates, history, references, options
    )
    activity = at(frames["activity"], 60)
    assert activity["relative_volume_tod_5m"] == pytest.approx(1)
    assert activity["relative_dollar_volume_tod_5m"] == pytest.approx(2)
    assert activity["relative_dollar_volume_tod_30m"] == pytest.approx(2)
    sparse = [{k: v.copy() for k, v in r.items()} for r in references]
    for r in sparse[:16]:
        r["dollar5"][:] = np.nan
    frames, _ = calculate_session(doubled, symbols, session, candidates, history, sparse, options)
    assert at(frames["activity"], 60)["relative_dollar_volume_tod_5m"] is None
    assert at(frames["activity"], 60)["relative_volume_tod_5m"] is not None
    missing = doubled.with_columns(
        pl.when(pl.col("timestamp") == session["open"] + timedelta(minutes=59))
        .then(None)
        .otherwise(pl.col("vwap"))
        .alias("vwap")
    )
    frames, _ = calculate_session(
        missing, symbols, session, candidates, history, references, options
    )
    assert at(frames["activity"], 60)["relative_dollar_volume_tod_5m"] is None


def test_coverage_reasons_separate_warmup_current_history_and_cohort_threshold(snapshot):
    from dead_reckoning.research.feature_coverage import classify_nulls

    bars, symbols, session, candidates, history, references, options = snapshot
    bars = bars.filter(
        ~(
            (pl.col("symbol") == "AAA")
            & (pl.col("timestamp") == session["open"] + timedelta(minutes=59))
        )
    )
    references = [{k: v.copy() for k, v in r.items()} for r in references]
    for r in references[:16]:
        r["dollar5"][:] = np.nan
    frames, _ = calculate_session(bars, symbols, session, candidates, history, references, options)
    frame = candidates
    for f in frames.values():
        frame = frame.join(
            f.drop("session_date"), on=["symbol", "decision_timestamp_utc"], validate="1:1"
        )
    grid = minute_grid(bars, symbols, session["open"], 210)
    reasons = classify_nulls(frame, symbols, grid, history, references, options)
    target = (frame["symbol"] == "AAA") & (frame["decision_minute"] == 60)
    other = (frame["symbol"] == "BBB") & (frame["decision_minute"] == 60)
    early = (frame["symbol"] == "AAA") & (frame["decision_minute"] == 5)
    assert reasons["rv_60m"][early.to_numpy()].item() == 1
    assert reasons["rv_60m"][target.to_numpy()].item() == 2
    assert reasons["relative_dollar_volume_tod_5m"][other.to_numpy()].item() == 3
    assert reasons["xs_rv15_percentile"][other.to_numpy()].item() == 4
    assert reasons["xs_rv15_percentile"][target.to_numpy()].item() == 2
