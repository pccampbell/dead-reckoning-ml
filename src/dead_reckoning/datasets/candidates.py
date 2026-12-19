"""Policy-independent scheduled decisions from the corrected prior-only universe."""

import logging
from datetime import date, timedelta
from importlib.metadata import version
from itertools import groupby
from time import monotonic

import duckdb
import polars as pl

from dead_reckoning.config import validate_range
from dead_reckoning.data.history import HistoricalAccess, read_universe
from dead_reckoning.data.ingestion.manifest import coverage_fingerprint
from dead_reckoning.data.universe.liquidity import UNIVERSE_ALGORITHM, current_universe
from dead_reckoning.datasets.artifacts import (
    artifact_path,
    completed,
    connection,
    digest,
    finish_run,
    open_artifact,
    plan_partitions,
    sessions,
    write_partition,
    writer_lock,
)
from dead_reckoning.datasets.compatibility import SEMANTIC_VERSION

log = logging.getLogger(__name__)
UTC_US = pl.Datetime("us", "UTC")


def candidate_definition(config):
    return {
        "kind": "candidates",
        "schema_version": 1,
        "semantic_version": SEMANTIC_VERSION,
        "configuration": config.dataset.candidates.model_dump(mode="json"),
        "universe": config.universe.model_dump(exclude={"ingestion_rank"}),
        "universe_algorithm": UNIVERSE_ALGORITHM,
        "calendar": "XNYS",
        "calendar_version": version("exchange-calendars"),
        "data_conventions": {
            "feed": config.data.feed,
            "adjustment": config.data.adjustment,
            "provider": config.data.provider,
            "asof": "-",
        },
    }


def make_candidates(members, session, options):
    """Every regular-session decision remains present, even if no price bar exists."""
    minutes = int((session["close"] - session["open"]).total_seconds() / 60)
    grid = pl.DataFrame(
        {
            "decision_minute": pl.Series(
                range(0, minutes, options.decision_minutes),
                dtype=pl.UInt16,
            )
        }
    )
    result = (
        members.select(
            "symbol",
            pl.col("liquidity_rank").cast(pl.UInt32).alias("universe_rank"),
            pl.col("trailing_median_dollar_volume").cast(pl.Float64).alias("prior_liquidity"),
            pl.col("feature_date").alias("universe_feature_date"),
        )
        .join(grid, how="cross")
        .with_columns(
            pl.lit(session["session_date"], dtype=pl.Date).alias("session_date"),
            pl.lit(session["open"], dtype=UTC_US).alias("session_open_utc"),
            pl.lit(session["close"], dtype=UTC_US).alias("session_close_utc"),
            (
                pl.lit(session["open"], dtype=UTC_US)
                + pl.duration(minutes=pl.col("decision_minute"))
            ).alias("decision_timestamp_utc"),
        )
        .sort(["symbol", "decision_timestamp_utc"])
    )
    if result.filter(pl.col("universe_feature_date") >= pl.col("session_date")).height:
        raise ValueError("Universe uses current/future daily information")
    return result


def checked_universe(config, start, end):
    current = current_universe(config.data.root)
    if current is None:
        raise ValueError("Corrected universe is missing; run 'universe build' first")
    folder, meta = current
    expected = {
        **config.universe.model_dump(exclude={"ingestion_rank"}),
        "algorithm": UNIVERSE_ALGORITHM,
        "calendar_version": version("exchange-calendars"),
    }
    if any(meta.get(key) != value for key, value in expected.items()):
        raise ValueError("Corrected universe definition is stale; run 'universe build' first")
    if date.fromisoformat(meta["start"]) > start or date.fromisoformat(meta["end"]) < end:
        raise ValueError("Corrected universe does not cover this range; run 'universe build'")
    with duckdb.connect(str(config.data.root / "metadata/ingestion.duckdb"), read_only=True) as db:
        if meta["daily_fingerprint"] != coverage_fingerprint(db, "daily_bars"):
            raise ValueError("Daily sources changed; run 'universe build' before candidates")
    return folder, meta


def build_candidates(config, start=None, end=None, output_id=None, rebuild=False):
    started = monotonic()
    start, end = start or config.dataset.start, end or config.dataset.end
    validate_range(start, end)
    schedule = sessions(start, end)
    if not schedule:
        raise ValueError("No regular trading sessions in requested range")
    source, source_meta = checked_universe(config, start, end)
    definition = candidate_definition(config)
    output_id = output_id or f"candidates_{digest(definition)[:16]}"
    built = skipped = 0
    with writer_lock(artifact_path(config.data.root, "candidates", output_id)):
        folder, meta = open_artifact(
            config.data.root, "candidates", "candidates", definition, output_id
        )
        plan_partitions(folder, meta, [s["session_date"] for s in schedule])
        with connection(config, config.data.root) as db:
            for _, month_iterator in groupby(
                schedule,
                lambda row: (
                    row["session_date"].year,
                    row["session_date"].month,
                ),
            ):
                month = list(month_iterator)
                members = read_universe(
                    db,
                    source / "daily_liquidity.parquet",
                    month[0]["session_date"],
                    month[-1]["session_date"] + timedelta(days=1),
                    config.dataset.candidates.universe_size,
                )
                symbols_by_day = {day: f["symbol"].to_list() for day, f in members.items()}
                access = HistoricalAccess(config.data.root, month, symbols_by_day)
                for session in month:
                    day = session["session_date"]
                    selected = members.get(day)
                    if selected is None or selected.is_empty():
                        raise ValueError(
                            f"No eligible universe on {day}; no candidates silently omitted"
                        )
                    # Request completion gates the build, never which individual rows qualify.
                    access.plan(day)
                    dependency = {
                        "prior_members": digest(
                            selected.select(
                                "symbol",
                                "liquidity_rank",
                                "feature_date",
                                "trailing_median_dollar_volume",
                            )
                            .sort("symbol")
                            .to_dicts()
                        ),
                        "session_open": str(session["open"]),
                        "session_close": str(session["close"]),
                    }
                    if completed(folder, meta, day, dependency, rebuild):
                        skipped += 1
                        continue
                    frame = make_candidates(selected, session, config.dataset.candidates)
                    write_partition(
                        folder,
                        meta,
                        day,
                        frame,
                        dependency,
                        {
                            "symbols": selected.height,
                            "universe_generation": source_meta["generation"],
                            "decisions_per_symbol": frame.height // selected.height,
                            "minute_request_coverage": "complete; bars never gate candidates",
                        },
                    )
                    built += 1
                    log.info("Candidates %s: %s rows", day, frame.height)
        return finish_run(folder, meta, start, end, built, skipped, started, config)
