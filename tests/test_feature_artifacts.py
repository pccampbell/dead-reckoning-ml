"""Bounded integration: independent artifacts, lookback provenance, resume and joins."""

from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from dead_reckoning.config import AssemblyConfig, CandidateConfig, Config
from dead_reckoning.data.calendar import session_schedule
from dead_reckoning.data.ingestion.manifest import Manifest
from dead_reckoning.data.storage.parquet import read_metadata, write_pages
from dead_reckoning.datasets.artifacts import (
    digest,
    file_hash,
    open_artifact,
    partition_path,
    read_artifact,
    write_partition,
)
from dead_reckoning.datasets.assembly import build_assembly
from dead_reckoning.datasets.candidates import make_candidates
from dead_reckoning.datasets.features import GROUPS, build_features
from dead_reckoning.datasets.labels.build import build_labels
from dead_reckoning.features.definitions import CATALOG


@pytest.fixture
def history_config(tmp_path):
    config = Config.model_validate(
        {
            "data": {"root": tmp_path},
            "query": {"memory_limit": "256MB", "threads": 1},
            "dataset": {"start": "2019-11-27", "end": "2019-11-30"},
            "features": {
                "candidate_id": "cohort",
                "reference_sessions": 5,
                "min_reference_sessions": 2,
                "artifact_ids": {g: f"test_{g}" for g in GROUPS},
            },
        }
    )
    full = session_schedule(date(2019, 10, 15), config.dataset.end)[-23:]
    symbols = ["AAA", "BBB", "SPY"]
    raw = []
    daily = []
    for i, session in enumerate(full):
        day = session["session_date"]
        minutes = int((session["close"] - session["open"]).total_seconds() / 60)
        for si, symbol in enumerate(symbols):
            for k in range(minutes):
                close = 100 + i * 0.01 + k * 0.001 * (si + 1)
                raw.append(
                    {
                        "symbol": symbol,
                        "timestamp": session["open"] + timedelta(minutes=k),
                        "open": close,
                        "high": close + 0.01,
                        "low": close - 0.01,
                        "close": close,
                        "volume": 100.0,
                        "vwap": close,
                        "trade_count": 10,
                    }
                )
            daily.append(
                {
                    "symbol": symbol,
                    "timestamp": datetime(day.year, day.month, day.day, 5, tzinfo=UTC),
                    "open": 100 + i * 0.01,
                    "high": 101 + i * 0.01,
                    "low": 99 + i * 0.01,
                    "close": 100.5 + i * 0.01,
                    "volume": 100000.0,
                    "vwap": 100.5,
                    "trade_count": 10000,
                }
            )
    for dataset, rows, timeframe in (("minute_bars", raw, "1Min"), ("daily_bars", daily, "1Day")):
        write_pages(
            tmp_path / f"raw/{dataset}/history.parquet",
            [pl.from_dicts(rows)],
            {
                "schema_version": 1,
                "dataset": dataset,
                "provider": "alpaca",
                "feed": "sip",
                "adjustment": "raw",
                "asof": "-",
                "timeframe": timeframe,
                "start": str(full[0]["session_date"]),
                "end": str(config.dataset.end),
                "symbols": symbols,
                "ingested_at": "2026-01-01T00:00:00+00:00",
            },
        )
    with Manifest(tmp_path):
        pass
    folder, meta = open_artifact(
        tmp_path,
        "candidates",
        "cohort",
        {
            "kind": "candidates",
            "semantic_version": 1,
            "configuration": CandidateConfig(universe_size=2).model_dump(),
        },
        "cohort",
    )
    for session in session_schedule(config.dataset.start, config.dataset.end):
        members = pl.DataFrame(
            {
                "symbol": symbols[:2],
                "liquidity_rank": [1, 2],
                "trailing_median_dollar_volume": [1e7, 1e6],
                "feature_date": [session["session_date"] - timedelta(days=1)] * 2,
            }
        )
        frame = make_candidates(members, session, CandidateConfig(universe_size=2))
        write_partition(folder, meta, session["session_date"], frame, "source", {})
    labels = build_labels(config, "cohort", output_id="primary", fixed_id="fixed")
    assert len(labels) == 2
    config.assembly = AssemblyConfig(
        candidate_id="cohort",
        feature_ids=config.features.artifact_ids,
        label_ids={"primary": "primary", "fixed": "fixed"},
        feature_columns=list(CATALOG),
        output_id="assembled",
    )
    return config


def test_independent_generation_new_members_resume_extension_and_assembly(history_config):
    config = history_config
    first = build_features(config, end=date(2019, 11, 28))
    assert all(r["built_partitions"] == 1 for r in first)
    extended = build_features(config)
    assert all(r["built_partitions"] == r["skipped_partitions"] == 1 for r in extended)
    resumed = build_features(config)
    assert all(r["built_partitions"] == 0 and r["skipped_partitions"] == 2 for r in resumed)
    folder, meta = read_artifact(config.data.root, "features", "test_activity")
    frame = pl.read_parquet(partition_path(folder, date(2019, 11, 27)))
    newly_eligible = frame.filter(
        (pl.col("symbol") == "BBB") & (pl.col("decision_timestamp_utc").dt.hour() == 16)
    )
    assert newly_eligible["relative_volume_tod_5m"].drop_nulls().len() > 0
    assert np.allclose(newly_eligible["relative_volume_tod_5m"].drop_nulls(), 1)
    assert (
        meta["partitions"]["2019-11-27"]["summary"]["source_proof"]["queries"][0]["days"][0]
        < "2019-11-27"
    )
    original = {
        g: digest(read_artifact(config.data.root, "features", f"test_{g}")[1]["partitions"])
        for g in GROUPS
        if g != "activity"
    }
    rebuilt = build_features(config, groups=["activity"], start=date(2019, 11, 29), rebuild=True)
    assert rebuilt[0]["built_partitions"] == 1
    assert all(
        digest(read_artifact(config.data.root, "features", f"test_{g}")[1]["partitions"]) == value
        for g, value in original.items()
    )
    assembled = build_assembly(config)
    assert assembled["built_partitions"] == 2 and assembled["rows"] == 240
    assert build_assembly(config)["built_partitions"] == 0
    _, combined = read_artifact(config.data.root, "assembled", "assembled")
    assert len(combined["column_roles"]["features"]) == 81
    assert "label_primary__missing_minutes" in combined["column_roles"]["diagnostics"]
    # Select a smaller feature set and a different existing target without touching sources.
    feature_metadata = {
        g: file_hash(read_artifact(config.data.root, "features", f"test_{g}")[0] / "metadata.json")
        for g in GROUPS
    }
    config.assembly = config.assembly.model_copy(
        update={
            "feature_ids": {"intraday": "test_intraday"},
            "label_ids": {"fixed": "fixed"},
            "feature_columns": ["ret_5m", "rv_15m"],
            "output_id": "fixed_subset",
        }
    )
    assert build_assembly(config)["rows"] == 240
    _, subset = read_artifact(config.data.root, "assembled", "fixed_subset")
    assert subset["column_roles"]["features"] == ["ret_5m", "rv_15m"]
    assert all(name.startswith("label_fixed__") for name in subset["column_roles"]["targets"])
    assert all(
        file_hash(read_artifact(config.data.root, "features", f"test_{g}")[0] / "metadata.json")
        == value
        for g, value in feature_metadata.items()
    )


@pytest.mark.parametrize("change", ["file", "manifest"])
def test_changed_lookback_sources_invalidate_features_and_assembly(history_config, change):
    import os

    config = history_config
    build_features(config)
    build_assembly(config)
    if change == "file":
        path = config.data.root / "raw/minute_bars/history.parquet"
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    else:
        import duckdb

        with duckdb.connect(str(config.data.root / "metadata/ingestion.duckdb")) as db:
            db.execute("UPDATE coverage SET row_count=row_count+1 WHERE dataset='minute_bars'")
    with pytest.raises(ValueError, match="Stale dependency"):
        build_features(config, groups=["activity"])
    with pytest.raises(ValueError, match="Stale feature"):
        build_assembly(config)


def test_current_and_future_daily_prices_do_not_change_prior_daily_features(
    history_config, monkeypatch
):
    from dead_reckoning.data.history import HistoricalAccess

    def minute_read_forbidden(*args, **kwargs):
        raise AssertionError("Daily-only groups must not extract minute bars")

    monkeypatch.setattr(HistoricalAccess, "iter_sessions", minute_read_forbidden)
    config = history_config
    day = config.dataset.start
    end = day + timedelta(days=1)
    build_features(config, groups=["daily"], end=end)
    folder, _ = read_artifact(config.data.root, "features", "test_daily")
    before = pl.read_parquet(partition_path(folder, day))
    path = config.data.root / "raw/daily_bars/history.parquet"
    metadata = read_metadata(path)
    changed = pl.read_parquet(path).with_columns(
        [
            pl.when(pl.col("timestamp").dt.date() >= day)
            .then(pl.col(k) * 2)
            .otherwise(pl.col(k))
            .alias(k)
            for k in ("open", "high", "low", "close")
        ]
    )
    write_pages(path, [changed], metadata)
    build_features(config, groups=["daily"], end=end, rebuild=True)
    assert before.equals(pl.read_parquet(partition_path(folder, day)))


def test_assembly_rejects_different_candidate_source(history_config):
    config = history_config
    build_features(config)
    _, candidate = read_artifact(config.data.root, "candidates", "cohort")
    open_artifact(config.data.root, "candidates", "other", candidate["definition"], "other")
    _, label = read_artifact(config.data.root, "labels", "primary")
    definition = {**label["definition"], "source_candidate_id": "other"}
    open_artifact(config.data.root, "labels", "wrong", definition, "wrong")
    config.assembly.label_ids["primary"] = "wrong"
    with pytest.raises(ValueError, match="different candidate"):
        build_assembly(config)


def test_interrupted_feature_write_recovers_without_rebuilding_completed_group(
    history_config, monkeypatch
):
    from dead_reckoning.datasets import features

    original = features.write_partition
    calls = 0

    def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated interruption")
        return original(*args, **kwargs)

    monkeypatch.setattr(features, "write_partition", interrupted)
    with pytest.raises(RuntimeError, match="simulated"):
        build_features(history_config, end=date(2019, 11, 28))
    monkeypatch.setattr(features, "write_partition", original)
    results = build_features(history_config, end=date(2019, 11, 28))
    assert results[0]["skipped_partitions"] == 1
    assert all(r["built_partitions"] == 1 for r in results[1:])
