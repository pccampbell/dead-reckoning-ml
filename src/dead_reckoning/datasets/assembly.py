"""Join explicitly selected artifacts, preserving keys, null features and invalid targets."""

from itertools import groupby
from time import monotonic

import polars as pl

from dead_reckoning.config import validate_range
from dead_reckoning.data.calendar import session_schedule
from dead_reckoning.data.history import HistoricalAccess
from dead_reckoning.datasets.artifacts import (
    KEYS,
    artifact_path,
    completed,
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
from dead_reckoning.datasets.dependencies import validate_source_proof
from dead_reckoning.datasets.features import checked_candidates, exact_keys
from dead_reckoning.features.definitions import CATALOG

BARRIER_TARGETS = {
    "outcome": {"type": "classification", "valid_when": "label_valid"},
    "realized_trade_return": {"type": "regression", "valid_when": "label_valid"},
    "expiration_return": {
        "type": "conditional_regression",
        "valid_when": "label_valid and outcome == EXPIRE",
        "missing": "null for TP/SL exits and invalid labels; never substitute zero",
    },
}


def target_definitions(alias, meta):
    definition = meta["definition"]
    if definition["kind"] == "triple_barrier":
        return {f"label_{alias}__{name}": value for name, value in BARRIER_TARGETS.items()}
    return {
        f"label_{alias}__return_{h}m": {
            "type": "regression",
            "valid_when": f"valid_{h}m",
        }
        for h in definition["configuration"]["horizons"]
    }


def assembly_definition(selection, candidate, features, labels, root):
    return {
        "kind": "assembled",
        "schema_version": 1,
        "semantic_version": 2,
        "source_candidate_id": candidate["artifact_id"],
        "source_candidate_definition": digest(semantic_definition(candidate["definition"], root)),
        "configuration": selection.model_dump(exclude={"output_id"}),
        "feature_definitions": {
            g: digest(semantic_definition(m["definition"], root)) for g, (_, m) in features.items()
        },
        "label_definitions": {
            g: digest(semantic_definition(m["definition"], root)) for g, (_, m) in labels.items()
        },
        "modeling_targets": {
            k: v
            for alias, (_, m) in labels.items()
            for k, v in target_definitions(alias, m).items()
        },
    }


def assemble_frames(candidates, features, labels, allowlist):
    """Exact one-to-one joins with an explicit model-input boundary."""
    exact_keys(candidates, candidates)
    available = {}
    for group, frame in features.items():
        exact_keys(candidates, frame)
        for name in frame.columns:
            if name in CATALOG:
                if CATALOG[name]["group"] != group or name in available:
                    raise ValueError(f"Ambiguous or incorrect feature group for {name}")
                available[name] = group
    if not allowlist or len(set(allowlist)) != len(allowlist) or set(allowlist) - set(available):
        raise ValueError("Feature allowlist contains unavailable or prohibited columns")
    result = candidates
    for group, frame in features.items():
        columns = [k for k in allowlist if available[k] == group]
        if columns:
            result = result.join(frame.select(*KEYS, *columns), on=KEYS, how="left", validate="1:1")
    roles = {
        "identifiers": list(KEYS),
        "features": list(allowlist),
        "targets": [],
        "diagnostics": [k for k in candidates.columns if k not in KEYS],
    }
    for alias, frame in labels.items():
        exact_keys(candidates, frame)
        columns = [k for k in frame.columns if k not in {*KEYS, "session_date"}]
        rename = {k: f"label_{alias}__{k}" for k in columns}
        result = result.join(
            frame.select(*KEYS, *columns).rename(rename), on=KEYS, how="left", validate="1:1"
        )
        for name in columns:
            target = name in BARRIER_TARGETS or (name.startswith("return_") and name.endswith("m"))
            roles["targets" if target else "diagnostics"].append(rename[name])
    if result.height != candidates.height:
        raise ValueError("Assembly changed candidate row count")
    return result, roles


def build_assembly(config, start=None, end=None, output_id=None, rebuild=False):
    started = monotonic()
    selection, root = config.assembly, config.data.root
    if selection is None:
        raise ValueError("Configure assembly with explicit candidate, feature and label IDs")
    start, end = start or config.dataset.start, end or config.dataset.end
    validate_range(start, end)
    schedule = session_schedule(start, end)
    if not schedule:
        raise ValueError("No regular sessions requested")
    source, candidate = checked_candidates(root, selection.candidate_id, schedule)
    features = {
        g: read_artifact(root, "features", identifier)
        for g, identifier in selection.feature_ids.items()
    }
    labels = {
        g: read_artifact(root, "labels", identifier)
        for g, identifier in selection.label_ids.items()
    }
    for group, (_, meta) in features.items():
        if meta["definition"]["kind"] != "feature_group" or meta["definition"]["group"] != group:
            raise ValueError("Incorrect feature artifact group")
    for _, meta in labels.values():
        if meta["definition"]["kind"] not in {"triple_barrier", "fixed_horizon"}:
            raise ValueError("Unsupported target artifact kind")
    for _, meta in [*features.values(), *labels.values()]:
        definition = semantic_definition(meta["definition"], root)
        if definition["source_candidate_id"] != selection.candidate_id or (
            definition["source_candidate_definition"]
            != digest(semantic_definition(candidate["definition"], root))
        ):
            raise ValueError("Artifacts reference different candidate definitions")
    available = {name for group in features for name, d in CATALOG.items() if d["group"] == group}
    if set(selection.feature_columns) - available:
        raise ValueError("Assembly allowlist includes prohibited or unavailable features")
    definition = assembly_definition(selection, candidate, features, labels, root)
    identifier = output_id or selection.output_id or f"assembled_{digest(definition)[:16]}"
    with writer_lock(artifact_path(root, "assembled", identifier)):
        folder, meta = open_artifact(root, "assembled", "assembled", definition, identifier)
        meta["target_definitions"] = definition["modeling_targets"]
        plan_partitions(folder, meta, [s["session_date"] for s in schedule])
        built = skipped = 0
        for _, iterator in groupby(
            schedule, lambda s: (s["session_date"].year, s["session_date"].month)
        ):
            month = list(iterator)
            membership = {
                s["session_date"]: sorted(
                    set(
                        pl.read_parquet(
                            partition_path(source, s["session_date"]), columns=["symbol"]
                        )["symbol"]
                    )
                )
                for s in month
            }
            access = HistoricalAccess(root, month, membership)
            for session in month:
                day = session["session_date"]
                candidate_sha = candidate["partitions"][str(day)]["sha256"]
                dependency = {"candidate": candidate_sha, "features": {}, "labels": {}}
                for group, (location, source_meta) in features.items():
                    if not completed(location, source_meta, day):
                        raise ValueError(f"Missing feature session: {group} {day}")
                    part = source_meta["partitions"][str(day)]
                    validate_source_proof(root, part["summary"]["source_proof"], candidate_sha)
                    dependency["features"][group] = part["sha256"]
                for alias, (location, source_meta) in labels.items():
                    expected = {
                        "candidate_partition": candidate_sha,
                        "minute_sources": digest(access.plan(day).provenance),
                    }
                    if not completed(location, source_meta, day, expected):
                        raise ValueError(f"Missing label session: {alias} {day}")
                    dependency["labels"][alias] = source_meta["partitions"][str(day)]["sha256"]
                if completed(folder, meta, day, dependency, rebuild):
                    skipped += 1
                    continue
                candidates = pl.read_parquet(partition_path(source, day))
                feature_frames = {
                    g: pl.read_parquet(partition_path(p, day)) for g, (p, _) in features.items()
                }
                label_frames = {
                    g: pl.read_parquet(partition_path(p, day)) for g, (p, _) in labels.items()
                }
                frame, roles = assemble_frames(
                    candidates, feature_frames, label_frames, selection.feature_columns
                )
                meta["column_roles"] = roles
                summary = {
                    "null_features": {k: frame[k].null_count() for k in selection.feature_columns},
                    "rows_preserved": frame.height,
                }
                write_partition(folder, meta, day, frame, dependency, summary)
                built += 1
        return finish_run(folder, meta, start, end, built, skipped, started, config)
