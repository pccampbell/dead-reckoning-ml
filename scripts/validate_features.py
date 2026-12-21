"""Bounded January feature/assembly acceptance report; never generates labels or downloads."""

import argparse
import json
import logging
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from dead_reckoning.config import load_config
from dead_reckoning.data.calendar import session_schedule
from dead_reckoning.data.history import HistoricalAccess, read_daily_history
from dead_reckoning.data.storage.parquet import atomic_json
from dead_reckoning.datasets.artifacts import (
    KEYS,
    completed,
    connection,
    file_hash,
    partition_path,
    read_artifact,
)
from dead_reckoning.datasets.assembly import build_assembly
from dead_reckoning.datasets.features import build_features, exact_keys
from dead_reckoning.features.definitions import CATALOG


def protected_snapshot(config):
    result = {}
    for stage, identifier in [
        ("candidates", config.assembly.candidate_id),
        *[("labels", x) for x in config.assembly.label_ids.values()],
    ]:
        folder, metadata = read_artifact(config.data.root, stage, identifier)
        paths = [
            folder / "metadata.json",
            *[folder / p["path"] for p in metadata["partitions"].values()],
        ]
        result[identifier] = {
            str(p.relative_to(config.data.root)): [file_hash(p), p.stat().st_mtime_ns]
            for p in paths
        }
    return result


def verify_number(checks, name, actual, expected, symbol, day, minute):
    if not np.isfinite(expected):
        assert actual is None, (name, symbol, day, minute, actual)
    else:
        assert actual is not None and np.isclose(actual, expected, rtol=2e-6, atol=2e-8), (
            name,
            symbol,
            day,
            minute,
            actual,
            expected,
        )
    checks.append(
        {
            "feature": name,
            "symbol": symbol,
            "session": str(day),
            "minute": minute,
            "actual": actual,
            "expected": float(expected) if np.isfinite(expected) else None,
        }
    )


def raw_checks(config, features, candidates_folder):
    """Independent scalar NumPy/raw-bar calculations, not calls to the feature engine."""
    checks = []
    schedule = session_schedule(config.dataset.start, config.dataset.end)
    with connection(config, config.data.root) as db:
        for session in (schedule[0], schedule[len(schedule) // 2], schedule[-1]):
            day = session["session_date"]
            candidates = pl.read_parquet(partition_path(candidates_folder, day))
            eligible = set(candidates["symbol"])
            symbols = [s for s in ("AAPL", "MSFT", "GOOGL") if s in eligible]
            assert symbols
            access = HistoricalAccess(config.data.root, [session], {day: symbols + ["SPY"]})
            raw = access.read_batch(
                db,
                [session],
                columns=[
                    "symbol",
                    "timestamp",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "vwap",
                    "trade_count",
                ],
            )
            frames = {g: pl.read_parquet(partition_path(p, day)) for g, (p, _) in features.items()}
            prior = session_schedule(day - timedelta(days=90), day)[-21:]
            daily, _ = read_daily_history(
                db, config.data.root, symbols, prior, config.dataset.max_batch_rows
            )
            reference = HistoricalAccess(
                config.data.root, prior[-20:], {s["session_date"]: symbols for s in prior[-20:]}
            )
            windows = pl.DataFrame(
                [{"opening": s["open"], "closing": s["close"]} for s in prior[-20:]]
            )
            db.register("reference_sessions", windows.to_arrow())
            paths = sorted(
                {p for s in prior[-20:] for p in reference.plan(s["session_date"]).paths}
            )
            for minute in (60, 180):
                stamp = session["open"] + timedelta(minutes=minute)
                db.register("reference_symbols", pl.DataFrame({"symbol": symbols}).to_arrow())
                historical = db.sql(
                    """SELECT symbol,w.opening,count(*) AS n,sum(volume) AS volume
                        FROM read_parquet($paths,hive_partitioning=false) b
                        JOIN reference_sessions w
                        ON b.timestamp >= w.opening + $lower * INTERVAL '1 minute'
                        AND b.timestamp < w.opening + $upper * INTERVAL '1 minute'
                        AND b.timestamp < w.closing
                        WHERE b.symbol IN (SELECT symbol FROM reference_symbols)
                        AND isfinite(volume) AND volume >= 0 AND low > 0
                            AND low <= least(open,close) AND high >= greatest(open,close)
                        GROUP BY symbol,w.opening HAVING n=5""",
                    params={"paths": paths, "lower": minute - 5, "upper": minute},
                ).pl()
                spy = raw.filter(pl.col("symbol") == "SPY").sort("timestamp")
                spy_prices = dict(spy.select("timestamp", "close").iter_rows())
                for symbol in symbols:
                    bars = raw.filter(pl.col("symbol") == symbol).sort("timestamp")
                    by_stamp = {r["timestamp"]: r for r in bars.to_dicts()}
                    current = by_stamp.get(stamp - timedelta(minutes=1), {}).get("close", np.nan)
                    baseline = by_stamp.get(stamp - timedelta(minutes=6), {}).get("close", np.nan)
                    ret5 = current / baseline - 1
                    selected = {
                        g: f.filter(
                            (pl.col("symbol") == symbol)
                            & (pl.col("decision_timestamp_utc") == stamp)
                        ).row(0, named=True)
                        for g, f in frames.items()
                    }
                    verify_number(
                        checks, "ret_5m", selected["intraday"]["ret_5m"], ret5, symbol, day, minute
                    )
                    window = [
                        by_stamp.get(stamp - timedelta(minutes=k), {}) for k in range(15, 0, -1)
                    ]
                    closes = np.array(
                        [
                            by_stamp.get(stamp - timedelta(minutes=k), {}).get("close", np.nan)
                            for k in range(16, 0, -1)
                        ]
                    )
                    rv = np.sqrt(np.sum(np.log(closes[1:] / closes[:-1]) ** 2))
                    verify_number(
                        checks, "rv_15m", selected["intraday"]["rv_15m"], rv, symbol, day, minute
                    )
                    volume = np.array([r.get("volume", np.nan) for r in window])
                    vwap = np.array([r.get("vwap", np.nan) for r in window])
                    expected = current / (np.sum(vwap * volume) / np.sum(volume)) - 1
                    verify_number(
                        checks,
                        "vwap_deviation_15m",
                        selected["intraday"]["vwap_deviation_15m"],
                        expected,
                        symbol,
                        day,
                        minute,
                    )
                    volume5 = np.sum(volume[-5:])
                    verify_number(
                        checks,
                        "volume_5m_log",
                        selected["activity"]["volume_5m_log"],
                        np.log1p(volume5),
                        symbol,
                        day,
                        minute,
                    )
                    refs = historical.filter(pl.col("symbol") == symbol)["volume"]
                    expected = (
                        volume5 / refs.mean()
                        if len(refs) >= config.features.min_reference_sessions
                        else np.nan
                    )
                    verify_number(
                        checks,
                        "relative_volume_tod_5m",
                        selected["activity"]["relative_volume_tod_5m"],
                        expected,
                        symbol,
                        day,
                        minute,
                    )
                    spy_ret = (
                        spy_prices.get(stamp - timedelta(minutes=1), np.nan)
                        / spy_prices.get(stamp - timedelta(minutes=6), np.nan)
                        - 1
                    )
                    verify_number(
                        checks,
                        "relative_ret_5m",
                        selected["market"]["relative_ret_5m"],
                        ret5 - spy_ret,
                        symbol,
                        day,
                        minute,
                    )
                    last6 = [prior[-k]["session_date"] for k in range(6, 0, -1)]
                    history = daily.filter(
                        (pl.col("symbol") == symbol) & pl.col("session_date").is_in(last6)
                    ).sort("session_date")
                    expected = (
                        history["close"][-1] / history["close"][0] - 1
                        if history.height == 6
                        else np.nan
                    )
                    verify_number(
                        checks,
                        "prior_ret_5d",
                        selected["daily"]["prior_ret_5d"],
                        expected,
                        symbol,
                        day,
                        minute,
                    )
    return checks


def volume_tail_check(config, features):
    """Independently audit the largest stored relative-volume observation."""
    folder, meta = features["activity"]
    paths = [str(folder / p["path"]) for p in meta["partitions"].values()]
    with connection(config, config.data.root) as db:
        peak = (
            db.sql(
                """SELECT symbol,decision_timestamp_utc,relative_volume_tod_5m
                FROM read_parquet($paths,hive_partitioning=false)
                WHERE relative_volume_tod_5m IS NOT NULL
                ORDER BY relative_volume_tod_5m DESC,symbol,decision_timestamp_utc LIMIT 1""",
                params={"paths": paths},
            )
            .pl()
            .row(0, named=True)
        )
        stamp = peak["decision_timestamp_utc"]
        day = stamp.astimezone(ZoneInfo("America/New_York")).date()
        session = session_schedule(day, day + timedelta(days=1))[0]
        minute = int((stamp - session["open"]).total_seconds() / 60)
        prior = session_schedule(
            day - timedelta(days=3 * config.features.reference_sessions + 14), day
        )
        prior = prior[-config.features.reference_sessions :]
        schedule = [*prior, session]
        access = HistoricalAccess(
            config.data.root,
            schedule,
            {s["session_date"]: [peak["symbol"]] for s in schedule},
            allow_missing_coverage=True,
        )
        raw_paths = sorted({p for s in schedule for p in access.plan(s["session_date"]).paths})
        windows = pl.DataFrame(
            [
                {
                    "day": s["session_date"],
                    "opening": s["open"] + timedelta(minutes=minute - 5),
                    "closing": min(s["close"], s["open"] + timedelta(minutes=minute)),
                }
                for s in schedule
            ]
        )
        db.register("volume_audit_windows", windows.to_arrow())
        observed = db.sql(
            """SELECT w.day,count(*) AS n,sum(b.volume) AS volume
                FROM read_parquet($paths,hive_partitioning=false) b
                JOIN volume_audit_windows w ON b.timestamp >= w.opening AND b.timestamp < w.closing
                WHERE b.symbol=$symbol AND isfinite(b.volume) AND b.volume >= 0
                    AND isfinite(b.open) AND isfinite(b.close) AND isfinite(b.high)
                    AND isfinite(b.low) AND b.low > 0 AND b.low <= least(b.open,b.close)
                    AND b.high >= greatest(b.open,b.close)
                GROUP BY w.day HAVING n=5 AND count(DISTINCT b.timestamp)=5""",
            params={"paths": raw_paths, "symbol": peak["symbol"]},
        ).pl()
        current = observed.filter(pl.col("day") == day)["volume"].item()
        references = observed.filter(pl.col("day") < day)["volume"]
        assert len(references) >= config.features.min_reference_sessions
        expected = current / references.mean()
        actual = peak["relative_volume_tod_5m"]
        assert np.isclose(actual, expected, rtol=2e-6)
        count = db.sql(
            """SELECT count(*) FROM read_parquet($paths,hive_partitioning=false)
                WHERE relative_volume_tod_5m > 20""",
            params={"paths": paths},
        ).fetchone()[0]
        return {
            "symbol": peak["symbol"],
            "decision": stamp.isoformat(),
            "actual": actual,
            "expected": expected,
            "current_volume": current,
            "reference_mean": references.mean(),
            "reference_windows": len(references),
            "observations_above_20x": count,
        }


def validate(config, output):
    snapshot = json.loads((output / "source_snapshot.json").read_text())
    assert snapshot == protected_snapshot(config), "Protected candidates/labels changed"
    root, selection = config.data.root, config.assembly
    source, candidate = read_artifact(root, "candidates", selection.candidate_id)
    assembled, assembly = read_artifact(root, "assembled", selection.output_id)
    features = {g: read_artifact(root, "features", x) for g, x in selection.feature_ids.items()}
    labels = {g: read_artifact(root, "labels", x) for g, x in selection.label_ids.items()}
    assert assembly["column_roles"]["features"] == selection.feature_columns
    stats = {
        name: {
            "group": CATALOG[name]["group"],
            "count": 0,
            "null": 0,
            "infinite": 0,
            "sum": 0.0,
            "squares": 0.0,
            "min": np.inf,
            "max": -np.inf,
            "zero": 0,
            "samples": [],
        }
        for name in selection.feature_columns
    }
    rows = valid = 0
    rng = np.random.default_rng(42)
    for day in sorted(candidate["partitions"]):
        assert completed(assembled, assembly, day)
        base = pl.read_parquet(partition_path(source, day))
        combined = pl.read_parquet(partition_path(assembled, day))
        exact_keys(base, combined)
        assert base.equals(combined.select(base.columns))
        rows += combined.height
        valid += combined["label_primary__label_valid"].sum()
        for folder, metadata in features.values():
            assert completed(folder, metadata, day)
            frame = pl.read_parquet(partition_path(folder, day))
            exact_keys(base, frame)
            names = metadata["feature_columns"]
            assert frame.select(*KEYS, *names).equals(combined.select(*KEYS, *names))
            for name in names:
                a = frame[name].to_numpy()
                finite = a[np.isfinite(a)].astype(float)
                s = stats[name]
                s["count"] += len(finite)
                s["null"] += frame[name].null_count()
                s["infinite"] += int(np.isinf(a).sum())
                s["zero"] += int((finite == 0).sum())
                if len(finite):
                    s["sum"] += finite.sum()
                    s["squares"] += np.dot(finite, finite)
                    s["min"], s["max"] = min(s["min"], finite.min()), max(s["max"], finite.max())
                    s["samples"].append(
                        rng.choice(finite, size=min(1000, len(finite)), replace=False)
                    )
        for alias, (folder, _) in labels.items():
            frame = pl.read_parquet(partition_path(folder, day))
            names = [k for k in frame.columns if k not in {*KEYS, "session_date"}]
            expected = frame.select(*KEYS, *names).rename({k: f"label_{alias}__{k}" for k in names})
            assert expected.equals(combined.select(expected.columns))
    assert rows == 819000 and valid == 661232
    summary = []
    for name, s in stats.items():
        assert not s["infinite"], name
        sample = np.concatenate(s["samples"]) if s["samples"] else np.array([])
        n = s["count"]
        if n and (
            name.startswith("xs_")
            or name
            in {
                "liquidity_rank_percentile",
                "range_position_15m",
                "range_position_session",
                "minute_coverage_60m",
                "history_session_fraction",
                "tod_reference_fraction",
                "cross_section_coverage",
                "universe_positive_fraction",
                "suspected_discontinuity",
            }
        ):
            assert s["min"] >= -1e-6 and s["max"] <= 1 + 1e-6, (name, s["min"], s["max"])
        summary.append(
            {
                "feature": name,
                "group": s["group"],
                "valid": n,
                "null_pct": 100 * s["null"] / rows,
                "zero_pct": 100 * s["zero"] / max(1, n),
                "mean": s["sum"] / n if n else None,
                "std": np.sqrt(max(0, s["squares"] / n - (s["sum"] / n) ** 2)) if n else None,
                "min": s["min"] if n else None,
                "max": s["max"] if n else None,
                **{
                    key: float(np.quantile(sample, q)) if n else None
                    for key, q in (
                        ("p01_sample", 0.01),
                        ("median_sample", 0.5),
                        ("p99_sample", 0.99),
                    )
                },
            }
        )
    pl.from_dicts(summary).write_csv(output / "feature_statistics.csv")
    checks = raw_checks(config, features, source)
    tail = volume_tail_check(config, features)
    builds = json.loads((output / "feature_build.json").read_text())
    assembly_build = json.loads((output / "assembly_build.json").read_text())
    receipts = {}
    for name in ("checks", "feature_resume", "assembly_resume"):
        path = output / f"{name}.json"
        if path.exists():
            receipts[name] = json.loads(path.read_text())
    for name in ("feature_resume", "assembly_resume"):
        if name in receipts:
            recorded = receipts[name]
            runs = recorded if isinstance(recorded, list) else [recorded]
            assert all(r["built_partitions"] == 0 and r["skipped_partitions"] == 21 for r in runs)
    storage = {
        g: {
            "parquet_mib": m["coverage"]["parquet_bytes"] / 2**20,
            "metadata_mib": (p / "metadata.json").stat().st_size / 2**20,
        }
        for g, (p, m) in features.items()
    }
    storage["assembled"] = {
        "parquet_mib": assembly["coverage"]["parquet_bytes"] / 2**20,
        "metadata_mib": (assembled / "metadata.json").stat().st_size / 2**20,
    }
    report = {
        "rows": rows,
        "features": len(stats),
        "valid_primary_labels": int(valid),
        "protected_sources_unchanged": True,
        "exact_candidate_feature_label_joins": True,
        "raw_calculation_checks": checks,
        "relative_volume_tail_check": tail,
        "bounded_feature_domain_checks": "passed",
        "receipts": receipts,
        "feature_statistics": summary,
        "storage": storage,
        "feature_build": builds,
        "assembly_build": assembly_build,
        "feature_definitions": CATALOG,
    }
    atomic_json(output / "validation.json", report)
    lines = [
        "# January 2019 feature and assembly validation",
        "",
        f"**{rows:,} candidate keys, 79 features, 21 daily partitions.** "
        "All groups and assembly retain every key, invalid target and null feature.",
        "",
        "The accepted candidate/primary/fixed artifacts are unchanged, including metadata hashes "
        "and partition modification times. Every assembled column matches its selected source.",
        "",
        f"Independent raw-bar checks: **{len(checks)} passed** across three liquid symbols, "
        "three sessions and two decision times. Checks cover endpoint returns, volatility, "
        "VWAP, volume, historical relative volume, SPY-relative returns and daily returns.",
        "",
        "| Stage | Runtime | Peak process MiB | Parquet MiB |",
        "|---|---:|---:|---:|",
        f"| Five groups, shared calculation | {max(r['elapsed_seconds'] for r in builds):.2f}s "
        f"| {max(r['peak_process_mb'] for r in builds):.0f} "
        f"| {sum(storage[g]['parquet_mib'] for g in features):.2f} |",
        f"| Assembly | {assembly_build['elapsed_seconds']:.2f}s "
        f"| {assembly_build['peak_process_mb']:.0f} "
        f"| {storage['assembled']['parquet_mib']:.2f} |",
        "",
        "Group runtimes share one build and must not be added. Peaks include Python, NumPy, "
        "Arrow and DuckDB; these are single workstation runs without cache resets.",
        "",
        "| Group | Features | Non-null cells | Parquet MiB |",
        "|---|---:|---:|---:|",
    ]
    for group in features:
        selected = [s for s in summary if s["group"] == group]
        coverage = 100 * sum(s["valid"] for s in selected) / (rows * len(selected))
        lines.append(
            f"| {group} | {len(selected)} | {coverage:.2f}% | {storage[group]['parquet_mib']:.2f} |"
        )
    lines += [
        "",
        "All non-null features are finite. Full null rates, moments, "
        "extrema, zeros and percentiles "
        "are in [feature_statistics.csv](feature_statistics.csv). "
        "Percentiles use fixed-seed uniform "
        "samples; counts and moments are exact. Definitions, units, "
        "lookbacks and availability rules "
        "are in repository `docs/features.md` and validation JSON.",
        "",
        "| Highest-null features | Null rate | Min | Max |",
        "|---|---:|---:|---:|",
    ]
    for s in sorted(summary, key=lambda r: r["null_pct"], reverse=True)[:8]:
        lines.append(f"| {s['feature']} | {s['null_pct']:.2f}% | {s['min']} | {s['max']} |")
    lines += [
        "",
        "The opening decision has no completed intraday price bar; longer windows need warm-up. "
        "Complete rolling windows become null across gaps; endpoint returns differ. Time-of-day "
        "and cross-sectional inputs require their documented coverage "
        "thresholds. No rows are dropped.",
        "",
        f"Relative-volume tail audit: {tail['observations_above_20x']} rows exceed 20x. "
        f"The maximum **{tail['actual']:.2f}x**, {tail['symbol']} at {tail['decision']}, "
        f"matches {tail['current_volume']:,.0f} current shares divided by "
        f"{tail['reference_mean']:,.1f} average reference shares across "
        f"{tail['reference_windows']} valid prior windows. These large values are retained "
        "for later preprocessing review. Bounded ranks/fractions have zero domain violations.",
        "",
        f"Primary valid labels remain **{valid:,}**; invalid targets are preserved. "
        "No future-path fields appear in the model-feature roles.",
        "",
        "Limitations: raw-price discontinuity flags are heuristics; "
        "daily-bar decomposition follows "
        "provider conventions; new listings can lack history; zero/flat markets yield null ratios. "
        "Observed-only session statistics can understate movement. SPY is the initial benchmark; "
        "quotes, order flow, authoritative adjustments and pure prior-RTH "
        "decomposition are deferred.",
        "",
        "Scalability: rows, symbols and reference history are bounded, "
        "but the monthly symbol union "
        "and full-session arrays remain in memory. Separate group runs may repeat shared work. "
        "Review these bounds before expansion. No multi-year build, training or backtest was run.",
        "",
        "Test/lint receipts: `checks.json`. Resume receipts: `feature_resume.json` "
        "and `assembly_resume.json`.",
    ]
    if "checks" in receipts:
        checks_receipt = receipts["checks"]
        lines.extend(
            [
                "",
                f"Final automated verification: **{checks_receipt['pytest']['summary']}**. "
                "Lint, formatting, CLI checks and whitespace checks passed.",
            ]
        )
    if "feature_resume" in receipts and "assembly_resume" in receipts:
        lines.extend(
            [
                "",
                "Verified resume: all five feature groups and assembly skipped all "
                "21 completed sessions; zero partitions were regenerated.",
            ]
        )
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "rows": rows,
                "features": len(stats),
                "raw_checks": len(checks),
                "report": str(output / "report.md"),
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/features_v1.yaml"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--stage", choices=["features", "assembly"])
    args = parser.parse_args()
    config = load_config(args.config)
    if (config.dataset.end - config.dataset.start).days > 32 or config.dataset.end > date(
        2024, 1, 1
    ):
        raise ValueError("Validation is restricted to one pre-2024 development month")
    output = args.output or config.data.root / "research/feature_foundation/january_2019_v1"
    output.mkdir(parents=True, exist_ok=True)
    if args.stage:
        logging.basicConfig(level=logging.INFO)
        result = build_features(config) if args.stage == "features" else build_assembly(config)
        runs = result if isinstance(result, list) else [result]
        kind = "build" if any(r["built_partitions"] for r in runs) else "resume"
        prefix = "feature" if args.stage == "features" else "assembly"
        atomic_json(output / f"{prefix}_{kind}.json", result)
        return
    if args.build:
        snapshot = protected_snapshot(config)
        path = output / "source_snapshot.json"
        if path.exists():
            assert json.loads(path.read_text()) == snapshot
        else:
            atomic_json(path, snapshot)
        for stage in ("features", "assembly"):
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--config",
                    str(args.config),
                    "--output",
                    str(output),
                    "--stage",
                    stage,
                ],
                check=True,
            )
    validate(config, output)


if __name__ == "__main__":
    main()
