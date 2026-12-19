"""Generate independent targets from candidate partitions with shared bounded extraction."""

import logging
from contextlib import ExitStack
from itertools import groupby
from time import monotonic

import numpy as np
import polars as pl

from dead_reckoning.config import validate_range
from dead_reckoning.data.history import HistoricalAccess
from dead_reckoning.datasets.artifacts import (
    artifact_path,
    completed,
    connection,
    digest,
    finish_run,
    open_artifact,
    partition_path,
    plan_partitions,
    read_artifact,
    sessions,
    write_partition,
    writer_lock,
)
from dead_reckoning.datasets.compatibility import SEMANTIC_VERSION, semantic_definition
from dead_reckoning.datasets.labels.paths import price_grid, scan_paths
from dead_reckoning.datasets.labels.targets import barrier_targets, fixed_targets, target_summary

log = logging.getLogger(__name__)


def label_definition(candidate_meta, policy=None, horizons=None):
    return {
        "kind": "triple_barrier" if policy else "fixed_horizon",
        "schema_version": 1,
        "semantic_version": SEMANTIC_VERSION,
        "configuration": policy.model_dump(mode="json") if policy else {"horizons": horizons},
        "source_candidate_id": candidate_meta["artifact_id"],
        "source_candidate_definition": digest(
            semantic_definition(candidate_meta["definition"], None)
        ),
        "execution_delay": candidate_meta["definition"]["configuration"]["execution_delay"],
    }


def build_labels(
    config,
    candidate_id,
    start=None,
    end=None,
    policy_names=None,
    fixed=True,
    output_id=None,
    fixed_id=None,
    rebuild=False,
):
    started = monotonic()
    start, end = start or config.dataset.start, end or config.dataset.end
    validate_range(start, end)
    schedule = sessions(start, end)
    if not schedule:
        raise ValueError("No regular trading sessions in requested range")
    source, candidate_meta = read_artifact(config.data.root, "candidates", candidate_id)
    if candidate_meta["definition"]["kind"] != "candidates":
        raise ValueError("Expected a candidate artifact")
    names = ["original_60m"] if policy_names is None else policy_names
    options = {p.name: p for p in config.dataset.policies}
    if set(names) - set(options):
        raise ValueError(f"Unknown label policies: {sorted(set(names) - set(options))}")
    policies = [options[name] for name in dict.fromkeys(names)]
    if output_id and len(policies) != 1:
        raise ValueError("--output-id requires exactly one barrier policy")
    delay = candidate_meta["definition"]["configuration"]["execution_delay"]
    if any(p.execution_delay != delay for p in policies):
        raise ValueError("Label execution_delay must match the source candidate convention")
    horizons = config.dataset.fixed_horizons if fixed else []
    if not policies and not horizons:
        raise ValueError("Select a barrier policy or fixed-horizon targets")
    jobs = []
    with ExitStack() as stack:
        for policy in [*policies, *([None] if horizons else [])]:
            definition = label_definition(candidate_meta, policy, horizons)
            prefix = policy.name if policy else "fixed"
            identifier = (
                output_id if policy else fixed_id
            ) or f"{prefix}_{digest(definition)[:16]}"
            stack.enter_context(writer_lock(artifact_path(config.data.root, "labels", identifier)))
            folder, meta = open_artifact(config.data.root, "labels", prefix, definition, identifier)
            plan_partitions(folder, meta, [s["session_date"] for s in schedule])
            jobs.append(
                {"folder": folder, "meta": meta, "policy": policy, "built": 0, "skipped": 0}
            )
        db = stack.enter_context(connection(config, config.data.root))
        extraction_stats = {"queries": 0, "rows": 0, "max_batch_rows": 0, "max_frame_bytes": 0}
        for _, month_iterator in groupby(
            schedule,
            lambda row: (
                row["session_date"].year,
                row["session_date"].month,
            ),
        ):
            month = list(month_iterator)
            symbols_by_day = {}
            for session in month:
                day = session["session_date"]
                if not completed(source, candidate_meta, day):
                    raise ValueError(
                        f"Candidate partition {day} is not complete; build candidates first"
                    )
                symbols_by_day[day] = (
                    pl.read_parquet(
                        partition_path(source, day),
                        columns=["symbol"],
                    )["symbol"]
                    .unique()
                    .sort()
                    .to_list()
                )
            access = HistoricalAccess(
                config.data.root,
                month,
                symbols_by_day,
                config.dataset.extraction_batch,
                config.dataset.max_batch_rows,
            )
            work = {}
            for session in month:
                day = session["session_date"]
                dependency = {
                    "candidate_partition": candidate_meta["partitions"][str(day)]["sha256"],
                    "minute_sources": digest(access.plan(day).provenance),
                }
                pending = []
                for job in jobs:
                    if completed(job["folder"], job["meta"], day, dependency, rebuild):
                        job["skipped"] += 1
                    else:
                        pending.append(job)
                if pending:
                    work[day] = (pending, dependency)
            pending_schedule = [session for session in month if session["session_date"] in work]
            for session, bars in access.iter_sessions(db, pending_schedule):
                day = session["session_date"]
                pending, dependency = work[day]
                candidates = pl.read_parquet(partition_path(source, day))
                minutes = int((session["close"] - session["open"]).total_seconds() / 60)
                groups = {g["symbol"][0]: g for g in bars.partition_by("symbol")}
                active_policies = [j["policy"] for j in pending if j["policy"] is not None]
                active_fixed = horizons if any(j["policy"] is None for j in pending) else []
                scan_horizons = sorted({p.horizon for p in active_policies} | set(active_fixed))
                upper = sorted({p.tp for p in active_policies})
                lower = sorted({p.sl for p in active_policies})
                frames = [[] for _ in pending]
                for cohort in candidates.partition_by("symbol", maintain_order=True):
                    cohort = cohort.sort("decision_timestamp_utc")
                    symbol = cohort["symbol"][0]
                    decisions = cohort["decision_minute"].to_numpy().astype(int)
                    starts = decisions + delay
                    expected = int(session["open"].timestamp()) * 1_000_000 + decisions * 60_000_000
                    if not np.array_equal(
                        cohort["decision_timestamp_utc"].cast(pl.Int64).to_numpy(), expected
                    ):
                        raise ValueError("Candidate timestamps disagree with their session grid")
                    prices, present, good = price_grid(groups.get(symbol), session["open"], minutes)
                    evidence = scan_paths(
                        prices, present, good, starts, scan_horizons, upper, lower
                    )
                    for index, job in enumerate(pending):
                        frame = (
                            barrier_targets(cohort, evidence, job["policy"], session["open"])
                            if job["policy"]
                            else fixed_targets(cohort, evidence, horizons, session["open"])
                        )
                        frames[index].append(frame)
                for job, pieces in zip(pending, frames, strict=True):
                    frame = pl.concat(pieces)
                    if frame.height != candidates.height:
                        raise ValueError("Label artifact lost candidate observations")
                    kind = job["meta"]["definition"]["kind"]
                    write_partition(
                        job["folder"],
                        job["meta"],
                        day,
                        frame,
                        dependency,
                        target_summary(frame, kind, horizons),
                    )
                    job["built"] += 1
                    log.info("Labels %s %s: %s rows", job["meta"]["artifact_id"], day, frame.height)
            for key, value in access.extraction_stats.items():
                extraction_stats[key] = (
                    max(extraction_stats[key], value)
                    if key.startswith("max_")
                    else extraction_stats[key] + value
                )
        for job in jobs:
            job["meta"]["last_extraction"] = extraction_stats
        return [
            finish_run(
                j["folder"], j["meta"], start, end, j["built"], j["skipped"], started, config
            )
            for j in jobs
        ]
