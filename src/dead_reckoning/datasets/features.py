"""Independent feature-group artifacts over bounded, universe-independent lookbacks."""

import logging
from collections import deque
from contextlib import ExitStack
from datetime import timedelta
from itertools import groupby
from time import monotonic

import numpy as np
import polars as pl

from dead_reckoning.config import validate_range
from dead_reckoning.data.calendar import session_schedule
from dead_reckoning.data.history import HistoricalAccess, read_daily_history
from dead_reckoning.datasets.artifacts import (
    KEYS,
    artifact_path,
    completed,
    connection,
    digest,
    finish_run,
    open_artifact,
    partition_path,
    plan_partitions,
    read_artifact,
    write_partition,
    writer_lock,
)
from dead_reckoning.datasets.compatibility import semantic_definition
from dead_reckoning.datasets.dependencies import source_proof
from dead_reckoning.features.activity import activity_features, reference_snapshot
from dead_reckoning.features.context import market_features, quality_features
from dead_reckoning.features.daily import daily_features
from dead_reckoning.features.definitions import CATALOG, GROUP_VERSIONS, group_columns
from dead_reckoning.features.intraday import intraday_features, minute_grid

log = logging.getLogger(__name__)
RAW_COLUMNS = [
    "symbol",
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "trade_count",
    "vwap",
]
GROUPS = ("intraday", "activity", "daily", "market", "quality")


def feature_definition(candidate, group, options, root):
    used = {
        "intraday": ["session_min_coverage", "discontinuity_threshold"],
        "activity": ["reference_sessions", "min_reference_sessions"],
        "daily": ["discontinuity_threshold"],
        "market": ["reference_sessions", "min_reference_sessions", "cross_section_min_coverage"],
        "quality": ["reference_sessions", "discontinuity_threshold"],
    }[group]
    return {
        "kind": "feature_group",
        "schema_version": 1,
        "semantic_version": GROUP_VERSIONS[group],
        "group": group,
        "configuration": {k: getattr(options, k) for k in used},
        "source_candidate_id": candidate["artifact_id"],
        "source_candidate_definition": digest(semantic_definition(candidate["definition"], root)),
        "feature_definitions": {k: CATALOG[k] for k in group_columns(group)},
        "availability": "completed minute timestamp < decision; strictly prior daily sessions",
    }


def checked_candidates(root, identifier, schedule):
    folder, meta = read_artifact(root, "candidates", identifier)
    if meta["definition"]["kind"] != "candidates":
        raise ValueError("Expected a candidate artifact")
    for session in schedule:
        if not completed(folder, meta, session["session_date"]):
            raise ValueError(f"Missing candidate session {session['session_date']}")
    return folder, meta


def exact_keys(reference, frame):
    """Fail on missing, duplicate, null or unexpected keys before any join."""
    if frame.select(pl.any_horizontal(pl.col(KEYS).is_null()).any()).item():
        raise ValueError("Null observation keys")
    if frame.select(pl.struct(KEYS).n_unique()).item() != frame.height:
        raise ValueError("Duplicate observation keys")
    if not reference.select(KEYS).sort(KEYS).equals(frame.select(KEYS).sort(KEYS)):
        raise ValueError("Observation key coverage differs from candidates")


def selected_provenance(provenance, symbols, lower=None, upper=None):
    rows = [
        r
        for r in provenance["coverage"]
        if r["symbol"] in symbols
        and (lower is None or r["end_date"] > lower)
        and (upper is None or r["start_date"] < upper)
    ]
    paths = {r["path"] for r in rows}
    result = {
        "coverage": rows,
        "files": [f for f in provenance["files"] if f[0] in paths],
        "missing_symbols": sorted(set(symbols) & set(provenance.get("missing_symbols", []))),
    }
    if lower is not None:
        result.update(lower=lower, upper=upper)
    return result


def daily_grid(frame, symbols, schedule):
    names = {s: i for i, s in enumerate(symbols)}
    days = {s["session_date"]: i for i, s in enumerate(schedule)}
    result = {
        k: np.full((len(symbols), len(schedule)), np.nan)
        for k in ("open", "high", "low", "close", "volume")
    }
    for row in frame.iter_rows(named=True):
        if row["session_date"] not in days:
            continue
        i, j = names[row["symbol"]], days[row["session_date"]]
        o, h, lo, c = [row[k] for k in ("open", "high", "low", "close")]
        if any(v is None or not np.isfinite(v) for v in (o, h, lo, c)):
            continue
        if not 0 < lo <= min(o, c) <= max(o, c) <= h:
            continue
        for k in result:
            value = row[k]
            if value is not None and np.isfinite(value) and value >= 0:
                result[k][i, j] = value
    return result


def group_frame(candidates, values, rows, cutoffs, group):
    frame = candidates.select(*KEYS, "session_date")
    for name, matrix in values.items():
        selected = matrix[rows] if matrix.ndim == 1 else matrix[rows, cutoffs]
        frame = frame.with_columns(
            pl.Series(
                name, np.where(np.isfinite(selected), selected, np.nan), dtype=pl.Float32
            ).fill_nan(None)
        )
    if group == "daily":
        count = candidates["symbol"].n_unique()
        frame = frame.with_columns(
            (
                (candidates["universe_rank"].cast(pl.Float64) - 1) / (count - 1)
                if count > 1
                else pl.Series([None] * frame.height, dtype=pl.Float32)
            )
            .cast(pl.Float32)
            .alias("liquidity_rank_percentile")
        )
    if set(frame.columns) - {*KEYS, "session_date"} != set(group_columns(group)):
        raise ValueError(f"Calculated feature schema differs from catalogue: {group}")
    return frame.select(*KEYS, "session_date", *group_columns(group))


def store_group(job, candidates, frame, group, day, dependency, proof):
    exact_keys(candidates, frame)
    summary = {
        "null_counts": {k: frame[k].null_count() for k in group_columns(group)},
        "source_proof": proof,
    }
    write_partition(job["folder"], job["meta"], day, frame, dependency, summary)
    job["built"] += 1


def calculate_session(bars, symbols, session, candidates, history, references, options):
    """Storage-free composition, also usable to verify/live-evaluate a supplied snapshot."""
    minutes = int((session["close"] - session["open"]).total_seconds() / 60)
    grid = minute_grid(bars, symbols, session["open"], minutes)
    daily, previous = daily_features(history, options.discontinuity_threshold)
    intraday, _, discontinuity = intraday_features(grid, previous, options)
    activity, reference_count = activity_features(grid, references, options, intraday)
    rows = np.array([symbols.index(s) for s in candidates["symbol"]])
    offsets = candidates["decision_timestamp_utc"].cast(pl.Int64).to_numpy() - int(
        session["open"].timestamp() * 1_000_000
    )
    cutoffs = offsets // 60_000_000
    if np.any(offsets % 60_000_000) or np.any(cutoffs < 0) or np.any(cutoffs >= minutes):
        raise ValueError("Candidates are outside their scheduled decision grid")
    membership = np.zeros(grid["price"].shape, dtype=bool)
    membership[rows, cutoffs] = True
    market, xs_coverage = market_features(
        intraday, activity, membership, symbols.index("SPY"), options.cross_section_min_coverage
    )
    quality = quality_features(
        grid, references, reference_count, session, discontinuity, xs_coverage, options
    )
    groups = {
        "intraday": intraday,
        "activity": activity,
        "daily": daily,
        "market": market,
        "quality": quality,
    }
    frames = {g: group_frame(candidates, values, rows, cutoffs, g) for g, values in groups.items()}
    return frames, reference_snapshot(grid)


def build_features(config, candidate_id=None, groups=None, start=None, end=None, rebuild=False):
    started = monotonic()
    root, options = config.data.root, config.features
    candidate_id = candidate_id or options.candidate_id
    if not candidate_id:
        raise ValueError("Select --candidate-id or features.candidate_id explicitly")
    groups = options.groups if groups is None else groups
    if not groups or set(groups) - set(GROUPS) or len(set(groups)) != len(groups):
        raise ValueError("Select unique known feature groups")
    start, end = start or config.dataset.start, end or config.dataset.end
    validate_range(start, end)
    schedule = session_schedule(start, end)
    if not schedule:
        raise ValueError("No regular sessions requested")
    source, candidate = checked_candidates(root, candidate_id, schedule)
    jobs = {}
    with ExitStack() as stack:
        for group in groups:
            definition = feature_definition(candidate, group, options, root)
            identifier = options.artifact_ids.get(group) or f"{group}_{digest(definition)[:16]}"
            stack.enter_context(writer_lock(artifact_path(root, "features", identifier)))
            folder, meta = open_artifact(root, "features", group, definition, identifier)
            meta["feature_columns"] = group_columns(group)
            plan_partitions(folder, meta, [s["session_date"] for s in schedule])
            jobs[group] = {"folder": folder, "meta": meta, "built": 0, "skipped": 0}
        db = stack.enter_context(connection(config, root))
        for _, iterator in groupby(
            schedule, lambda s: (s["session_date"].year, s["session_date"].month)
        ):
            month = list(iterator)
            members = {
                s["session_date"]: set(
                    pl.read_parquet(partition_path(source, s["session_date"]), columns=["symbol"])[
                        "symbol"
                    ]
                )
                for s in month
            }
            symbols = sorted(set.union(*members.values()) | {"SPY"})
            if len(symbols) > options.max_symbols:
                raise ValueError("Monthly symbol union exceeds features.max_symbols")
            warmup = max(21, options.reference_sessions)
            prior = session_schedule(
                month[0]["session_date"] - timedelta(days=warmup * 3 + 14), month[0]["session_date"]
            )[-warmup:]
            full_schedule = prior + month
            access = HistoricalAccess(
                root,
                full_schedule,
                {s["session_date"]: symbols for s in full_schedule},
                config.dataset.extraction_batch,
                config.dataset.max_batch_rows,
                allow_missing_coverage=True,
            )
            daily_bars, daily_sources = read_daily_history(
                db, root, symbols, full_schedule[:-1], config.dataset.max_batch_rows
            )
            daily_arrays = daily_grid(daily_bars, symbols, full_schedule)
            pending, dependencies, proofs = {}, {}, {}
            for index, session in enumerate(full_schedule[len(prior) :], start=len(prior)):
                day = session["session_date"]
                dependencies[day], pending[day], proofs[day] = {}, [], {}
                for group, job in jobs.items():
                    selected = members[day] | ({"SPY"} if group == "market" else set())
                    dependency = {"candidate_sha256": candidate["partitions"][str(day)]["sha256"]}
                    if group != "daily":
                        dependency["current_minutes"] = selected_provenance(
                            access.plan(day).provenance, selected
                        )
                    if group in {"intraday", "daily", "quality"}:
                        dependency["daily_lookback"] = selected_provenance(
                            daily_sources, selected, full_schedule[index - 21]["session_date"], day
                        )
                    if group in {"activity", "market", "quality"}:
                        dependency["minute_lookback"] = [
                            {
                                "day": s["session_date"],
                                **selected_provenance(
                                    access.plan(s["session_date"]).provenance, selected
                                ),
                            }
                            for s in full_schedule[
                                max(0, index - options.reference_sessions) : index
                            ]
                        ]
                    dependencies[day][group] = digest(dependency)
                    proofs[day][group] = source_proof(dependency, selected, day)
                    if completed(job["folder"], job["meta"], day, digest(dependency), rebuild):
                        job["skipped"] += 1
                    else:
                        pending[day].append(group)
            days = [s for s in full_schedule if pending.get(s["session_date"])]
            if not days:
                continue
            index_by_day = {s["session_date"]: i for i, s in enumerate(full_schedule)}
            pending_groups = {g for selected in pending.values() for g in selected}
            if pending_groups == {"daily"}:
                for session in days:
                    day = session["session_date"]
                    candidates = pl.read_parquet(partition_path(source, day))
                    index = index_by_day[day]
                    history = {k: v[:, index - 21 : index] for k, v in daily_arrays.items()}
                    values, _ = daily_features(history, options.discontinuity_threshold)
                    rows = np.array([symbols.index(s) for s in candidates["symbol"]])
                    frame = group_frame(candidates, values, rows, None, "daily")
                    store_group(
                        jobs["daily"],
                        candidates,
                        frame,
                        "daily",
                        day,
                        dependencies[day]["daily"],
                        proofs[day]["daily"],
                    )
                continue
            first_index = next(i for i, s in enumerate(full_schedule) if s == days[0])
            last_index = next(i for i, s in enumerate(full_schedule) if s == days[-1])
            lookback = (
                options.reference_sessions
                if pending_groups & {"activity", "market", "quality"}
                else 0
            )
            work = full_schedule[max(0, first_index - lookback) : last_index + 1]
            references = deque(maxlen=options.reference_sessions)
            for session, bars in access.iter_sessions(db, work, RAW_COLUMNS):
                day = session["session_date"]
                if pending.get(day):
                    candidates = pl.read_parquet(partition_path(source, day))
                    index = index_by_day[day]
                    history = {k: v[:, index - 21 : index] for k, v in daily_arrays.items()}
                    frames, snapshot = calculate_session(
                        bars, symbols, session, candidates, history, references, options
                    )
                    for group in pending[day]:
                        frame, job = frames[group], jobs[group]
                        store_group(
                            job,
                            candidates,
                            frame,
                            group,
                            day,
                            dependencies[day][group],
                            proofs[day][group],
                        )
                    log.info(
                        "Features %s: %s rows; %s", day, candidates.height, ", ".join(pending[day])
                    )
                else:
                    minutes = int((session["close"] - session["open"]).total_seconds() / 60)
                    snapshot = reference_snapshot(
                        minute_grid(bars, symbols, session["open"], minutes)
                    )
                references.append(snapshot)
        return [
            finish_run(
                j["folder"], j["meta"], start, end, j["built"], j["skipped"], started, config
            )
            for j in jobs.values()
        ]
