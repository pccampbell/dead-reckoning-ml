"""Bounded January profiling; writes fresh artifacts and compares every output column."""

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from datetime import date
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import polars as pl

from dead_reckoning.config import load_config
from dead_reckoning.data import history
from dead_reckoning.datasets import artifacts, candidates
from dead_reckoning.datasets.labels import build as labels
from dead_reckoning.datasets.labels import targets


class Timings:
    def __init__(self):
        self.seconds = Counter()
        self.calls = Counter()
        self.stack = []

    def wrap(self, stage, function):
        def measured(*args, **kwargs):
            node = [perf_counter(), 0.0]
            self.stack.append(node)
            try:
                return function(*args, **kwargs)
            finally:
                duration = perf_counter() - node[0]
                self.stack.pop()
                self.seconds[stage] += duration - node[1]
                self.calls[stage] += 1
                if self.stack:
                    self.stack[-1][1] += duration

        return measured


def profile(tag, output, batch=None):
    config = load_config(Path("configs/dataset_v1.yaml"))
    if (
        config.dataset.end > date(2024, 1, 1)
        or (config.dataset.end - config.dataset.start).days > 32
    ):
        raise ValueError("This benchmark is limited to one pre-2024 development month")
    if batch:
        config.dataset.extraction_batch = batch
        config.dataset.max_batch_rows = 5_000_000
    timings = Timings()
    specifications = [
        (candidates, "read_universe", "universe_lookup"),
        (candidates, "make_candidates", "candidate_construction"),
        (history, "minute_inventory", "manifest_lookup"),
        (history.HistoricalAccess, "read_batch", "minute_extraction"),
        (history.HistoricalAccess, "plan", "input_provenance"),
        (labels, "price_grid", "price_grid"),
        (labels, "scan_paths", "first_touch"),
        (labels, "barrier_targets", "target_construction"),
        (labels, "fixed_targets", "target_construction"),
        (targets, "resolve_paths", "missing_bar_calculation"),
        (targets, "target_summary", "target_summary"),
        (labels, "target_summary", "target_summary"),
        (artifacts, "atomic_json", "artifact_metadata_hashing"),
        (artifacts, "file_hash", "artifact_metadata_hashing"),
        (artifacts, "write_pages", "parquet_write"),
        (candidates, "write_partition", "partition_checks"),
        (labels, "write_partition", "partition_checks"),
    ]
    started = perf_counter()
    with ExitStack() as stack:
        for module, name, stage in specifications:
            stack.enter_context(
                patch.object(module, name, timings.wrap(stage, getattr(module, name)))
            )
        c = candidates.build_candidates(config, output_id=f"perf_{tag}_candidates")
        result = labels.build_labels(
            config,
            "foundation_2019_v2",
            output_id=f"perf_{tag}_barrier",
            fixed_id=f"perf_{tag}_fixed",
        )
    wall = perf_counter() - started
    assert c["built_partitions"] == 21 and all(r["built_partitions"] == 21 for r in result)
    for stage, reference, generated in [
        ("candidates", "foundation_2019_v2", c["artifact_id"]),
        ("labels", "foundation_original_60m_v2", result[0]["artifact_id"]),
        ("labels", "foundation_fixed_v2", result[1]["artifact_id"]),
    ]:
        source, meta = artifacts.read_artifact(config.data.root, stage, reference)
        destination, _ = artifacts.read_artifact(config.data.root, stage, generated)
        for day in meta["partitions"]:
            a = pl.read_parquet(artifacts.partition_path(source, day)).sort(artifacts.KEYS)
            b = pl.read_parquet(artifacts.partition_path(destination, day)).sort(artifacts.KEYS)
            assert a.equals(b), (stage, day)
    report = {
        "tag": tag,
        "batch": batch,
        "max_batch_rows": config.dataset.max_batch_rows,
        "pipeline_seconds": wall,
        "candidates": c,
        "labels": result,
        "exclusive_stage_seconds": dict(timings.seconds),
        "stage_calls": dict(timings.calls),
        "all_columns_exactly_equal": True,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    artifacts.atomic_json(output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", choices=["daily", "weekly", "monthly"])
    args = parser.parse_args()
    profile(args.tag, args.output, args.batch)
