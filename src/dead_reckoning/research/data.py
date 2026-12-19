"""Calendar sampling, strictly prior daily eligibility, and bounded minute retrieval."""

import logging
import random
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from dead_reckoning.config import Config, LabelStudyConfig
from dead_reckoning.data.calendar import session_schedule

log = logging.getLogger(__name__)


def sampled_sessions(options: LabelStudyConfig) -> pl.DataFrame:
    groups = {}
    for row in session_schedule(options.start, options.end):
        day = row["session_date"]
        groups.setdefault((day.year, day.month), []).append(
            {"date": day, "open": row["open"], "close": row["close"]}
        )
    rng = random.Random(options.seed)
    selected = []
    for days in groups.values():
        selected.extend(rng.sample(days, min(len(days), options.sessions_per_month)))
    selected.sort(key=lambda row: row["date"])
    if options.max_sessions and len(selected) > options.max_sessions:
        # Deterministic spread through the calendar, retaining multi-year coverage.
        selected = [
            selected[i] for i in np.linspace(0, len(selected) - 1, options.max_sessions, dtype=int)
        ]
    if not selected:
        raise ValueError("No valid XNYS sessions in the research range")
    return pl.from_dicts(selected)


def decision_grid(minutes: int, options: LabelStudyConfig) -> tuple[np.ndarray, np.ndarray]:
    decisions = np.arange(0, minutes, options.decision_minutes)
    entries = decisions + options.execution_delay
    keep = entries + max(options.horizons) <= minutes
    return decisions[keep], entries[keep]


def query_connection(config: Config, temp: Path):
    return duckdb.connect(
        config={
            "threads": config.research.threads,
            "memory_limit": config.research.memory_limit,
            "temp_directory": str(temp),
            "preserve_insertion_order": False,
        }
    )


def prior_universe(db, paths: list[str], sessions: pl.DataFrame, config: Config) -> pl.DataFrame:
    """Research settings around shared strictly prior daily ranking and support."""
    from dead_reckoning.data.universe.features import prior_daily_features

    if config.universe.lookback_days != 20 or config.universe.min_history_days != 20:
        raise ValueError("Label study requires a prior 20-observation universe configuration")
    return prior_daily_features(
        db, paths, sessions, config.research.max_staleness_days, config.research.universe_size
    )
