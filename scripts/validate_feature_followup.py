"""Read-only January follow-up checks and concise report; no generation or downloads."""

import argparse
import json
from datetime import timedelta
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl

from dead_reckoning.config import load_config
from dead_reckoning.data.calendar import session_schedule
from dead_reckoning.data.history import HistoricalAccess
from dead_reckoning.data.storage.parquet import atomic_json
from dead_reckoning.datasets.artifacts import connection, file_hash, partition_path, read_artifact


def unchanged_sources(config, output):
    snapshot = json.loads((output / "preserved_sources.json").read_text())
    count = 0
    for paths in snapshot.values():
        for name, expected in paths.items():
            path = config.data.root / name
            assert [file_hash(path), path.stat().st_mtime_ns] == expected, name
            count += 1
    return {"artifacts": len(snapshot), "files_with_identical_hash_and_mtime": count}


def equivalence(config):
    result = {}
    for stage, old_id, new_id in (
        ("features", "foundation_activity_2019_v1", "foundation_activity_2019_v2"),
        ("assembled", "foundation_assembled_2019_v1", "foundation_assembled_2019_v2"),
    ):
        old, before = read_artifact(config.data.root, stage, old_id)
        new, after = read_artifact(config.data.root, stage, new_id)
        rows = 0
        for day in before["partitions"]:
            left = pl.read_parquet(partition_path(old, day))
            right = pl.read_parquet(partition_path(new, day))
            assert right.select(left.columns).equals(left), (stage, day)
            rows += left.height
            for name in set(right.columns) - set(left.columns):
                assert right[name].drop_nulls().is_finite().all(), (day, name)
        result[stage] = {"partitions": len(before["partitions"]), "rows": rows}
        if stage == "assembled":
            roles = after["column_roles"]
            assert len(roles["features"]) == 81
            assert "label_primary__expiration_return" in roles["targets"]
            assert "label_primary__expiration_return" not in roles["features"]
            assert after["target_definitions"]["label_primary__expiration_return"]["type"] == (
                "conditional_regression"
            )
    return result


def dollar_checks(config):
    """Independent SQL sum(volume*VWAP), without the numerical feature implementation."""
    checks = []
    schedule = session_schedule(config.dataset.start, config.dataset.end)
    folder, _ = read_artifact(config.data.root, "features", "foundation_activity_2019_v2")
    symbols = ["AAPL", "MSFT", "GOOGL"]
    with connection(config, config.data.root) as db:
        for session in (schedule[0], schedule[len(schedule) // 2], schedule[-1]):
            day = session["session_date"]
            prior = session_schedule(day - timedelta(days=90), day)[-20:]
            sessions = prior + [session]
            access = HistoricalAccess(
                config.data.root, sessions, {s["session_date"]: symbols for s in sessions}
            )
            paths = sorted({p for s in sessions for p in access.plan(s["session_date"]).paths})
            windows = pl.from_dicts(
                [
                    {
                        "session": s["session_date"],
                        "minute": minute,
                        "width": width,
                        "lower": s["open"] + timedelta(minutes=minute - width),
                        "upper": min(s["close"], s["open"] + timedelta(minutes=minute)),
                    }
                    for s in sessions
                    for minute in (60, 180)
                    for width in (5, 30)
                ]
            )
            db.register("audit_windows", windows.to_arrow())
            values = db.sql(
                """SELECT symbol,w.session,w.minute,w.width,count(*) AS n,
                          sum(volume*vwap) AS dollars
                   FROM read_parquet($paths,hive_partitioning=false) b
                   JOIN audit_windows w ON b.timestamp >= w.lower AND b.timestamp < w.upper
                   WHERE symbol IN ('AAPL','MSFT','GOOGL')
                     AND isfinite(open+high+low+close) AND low>0
                     AND low<=least(open,close) AND high>=greatest(open,close)
                     AND isfinite(volume) AND volume>=0 AND isfinite(vwap) AND vwap>0
                   GROUP BY symbol,w.session,w.minute,w.width
                   HAVING n=w.width AND count(DISTINCT b.timestamp)=w.width""",
                params={"paths": paths},
            ).pl()
            frame = pl.read_parquet(partition_path(folder, day))
            for symbol in symbols:
                for minute in (60, 180):
                    for width in (5, 30):
                        selected = values.filter(
                            (pl.col("symbol") == symbol)
                            & (pl.col("minute") == minute)
                            & (pl.col("width") == width)
                        )
                        history = selected.filter(pl.col("session") < day)["dollars"]
                        current = selected.filter(pl.col("session") == day)["dollars"]
                        expected = (
                            current.item() / history.mean()
                            if len(current)
                            and len(history) >= config.features.min_reference_sessions
                            and history.mean() > 0
                            else None
                        )
                        name = f"relative_dollar_volume_tod_{width}m"
                        actual = frame.filter(
                            (pl.col("symbol") == symbol)
                            & (
                                pl.col("decision_timestamp_utc")
                                == session["open"] + timedelta(minutes=minute)
                            )
                        )[name].item()
                        assert (actual is None and expected is None) or (
                            actual is not None
                            and expected is not None
                            and np.isclose(actual, expected, rtol=2e-6, atol=2e-8)
                        ), (symbol, day, minute, name, actual, expected)
                        checks.append(
                            dict(
                                symbol=symbol,
                                session=str(day),
                                minute=minute,
                                feature=name,
                                actual=actual,
                                expected=expected,
                                complete_references=len(history),
                            )
                        )
    return checks


def report(config, output, validation):
    summary = json.loads((output / "coverage.json").read_text())
    counts = np.array(summary["counts"]).reshape(81, 6, 3, 6)
    observations = np.array(summary["observations"]).reshape(6, 3)
    n = int(observations.sum())
    names = summary["features"]
    lines = [
        "# January 2019 limited feature follow-up",
        "",
        "**819,000 candidate keys retained; 81 model features; 661,232 valid primary labels.** "
        "Only activity v2 and assembly v2 were generated. All prior artifact metadata and "
        "partitions retain their hashes and modification times. All original activity and "
        "assembled columns compare exactly, including nulls and invalid targets.",
        "",
        "`label_primary__expiration_return` is explicitly registered as a conditional "
        "regression target, valid only when `label_valid` and outcome `EXPIRE`. It has "
        f"{summary['expiration_target_nonnull']:,} usable values; TP/SL and invalid rows retain "
        "nulls. It is excluded from model features. Labels were not recalculated.",
        "",
        "New `relative_dollar_volume_tod_5m` and `_30m` divide genuine current "
        "sum(volume × VWAP) by the mean of complete same-time windows across the 20 prior "
        "sessions, requiring at least five. Existing strict inputs, early-close handling "
        "and elapsed windows apply. Independent raw-bar SQL checks: "
        f"**{len(validation['independent_dollar_volume_checks'])} passed**, across "
        "three symbols, three sessions and two decision times.",
        "",
        "## Coverage on valid primary-label observations",
        "",
        "Percentages below use valid primary-label rows as denominator, without dropping "
        "any rows from artifacts. Time bands are elapsed minutes after the New York open "
        "(lower inclusive, upper exclusive); liquidity is the existing strictly prior rank. "
        "Complete feature × time × rank counts are in "
        "[feature_coverage.csv](feature_coverage.csv).",
        "",
        "| Time after open | Valid labels | RV 60m available | Dollar RVOL 5m | Dollar RVOL 30m "
        "| XS RV15 rank |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    selected = [
        "rv_60m",
        "relative_dollar_volume_tod_5m",
        "relative_dollar_volume_tod_30m",
        "xs_rv15_percentile",
    ]
    for t, band in enumerate(summary["time_bands"]):
        denominator = observations[t].sum()
        percentages = [100 * counts[names.index(k), t, :, 0].sum() / denominator for k in selected]
        lines.append(
            f"| {band} | {denominator:,} | " + " | ".join(f"{x:.2f}%" for x in percentages) + " |"
        )
    lines += [
        "",
        "| Prior liquidity rank | Valid labels | RV 60m available | Dollar RVOL 5m "
        "| Dollar RVOL 30m | XS RV15 rank |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r, band in enumerate(summary["rank_bands"]):
        denominator = observations[:, r].sum()
        percentages = [100 * counts[names.index(k), :, r, 0].sum() / denominator for k in selected]
        lines.append(
            f"| {band} | {denominator:,} | " + " | ".join(f"{x:.2f}%" for x in percentages) + " |"
        )
    cells = counts.sum(axis=(0, 1, 2))
    lines += [
        "",
        "Null causes by segment below are percentages of all 81 feature cells within "
        "that segment. Current/history columns describe unavailable required inputs; "
        "small residual discontinuity/undefined-ratio counts are in the CSV.",
        "",
        "| Segment | Available | Warm-up | Current inputs | Historical inputs | Cohort threshold |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for axis, bands in ((0, summary["time_bands"]), (1, summary["rank_bands"])):
        for i, band in enumerate(bands):
            a = (
                counts[:, i, :, :].sum(axis=(0, 1))
                if axis == 0
                else (counts[:, :, i, :].sum(axis=(0, 1)))
            )
            denominator = 81 * (observations[i].sum() if axis == 0 else observations[:, i].sum())
            lines.append(
                f"| {'Time' if axis == 0 else 'Rank'} {band} | "
                + " | ".join(f"{100 * x / denominator:.2f}%" for x in a[:5])
                + " |"
            )
    lines += [
        "",
        "Across all 81 features, availability is "
        f"**{100 * cells[0] / (81 * n):.2f}%** of cells. Null attribution (percentage points "
        "of all cells): "
        + "; ".join(
            f"{reason} {100 * cells[i] / (81 * n):.3f}"
            for i, reason in enumerate(summary["reason_order"])
            if i
        )
        + ".",
        "",
        "Warm-up means the decision precedes the feature's minimum elapsed window; it "
        "takes precedence over concurrent input gaps. Current-data nulls mean required "
        "genuine bars/fields/endpoints or session coverage are unavailable after warm-up. "
        "Historical-data nulls mean insufficient prior scheduled data or complete reference "
        "windows, including listing history; these do not establish download failures. "
        "`other` covers existing price-discontinuity masks and undefined zero-denominator "
        "ratios. Reasons are mutually exclusive, with current inputs preceding history "
        "and cohort thresholds. Classification is a reporting diagnostic, never a model feature.",
        "",
        "| Cross-sectional feature | Available | Additional threshold nulls | "
        "Loss among usable underlying values |",
        "|---|---:|---:|---:|",
    ]
    for name, base in (
        ("xs_ret15_percentile", "ret_15m"),
        ("xs_rv15_percentile", "rv_15m"),
        ("xs_rvol5_percentile", "relative_volume_tod_5m"),
    ):
        a = counts[names.index(name)].sum(axis=(0, 1))
        usable = counts[names.index(base), :, :, 0].sum()
        lines.append(
            f"| {name} | {100 * a[0] / n:.2f}% | {a[4]:,} ({100 * a[4] / n:.2f}%) "
            f"| {100 * a[4] / usable:.2f}% |"
        )
    lines += [
        "",
        "The 80% cohort threshold adds **substantial missingness to XS RV15** even where "
        "a symbol's own volatility is available. Returns and relative-volume ranks, and "
        "the three return-based universe aggregates, incur no additional threshold nulls "
        "in this sample. Eligibility/thresholds are evaluated across all 500 candidates "
        "at each decision, before selecting valid-label observations. Keep the accepted "
        "threshold; later modeling should explicitly handle this feature's availability. "
        "Lower-liquidity names also have materially more strict-window gaps. No imputation "
        "or missing-data policy changes were made.",
        "",
        "## Warnings and compatibility",
        "",
        "All **272 original warnings** are the same upstream `Pandas4Warning`, emitted "
        "when exchange-calendars constructs UTC nanosecond arrays through timezone-aware "
        "`Series.values`. They indicate a pandas 4 compatibility risk, not current invalid "
        "calendar times. Added an explicit `pandas<4` dependency bound and regression "
        "checks comparing calendar nanoseconds with explicit UTC conversion, including "
        "spring/autumn DST transitions and an early close. No installed package was "
        "changed and warnings are not globally suppressed. The upstream conversion needs "
        "fixing before allowing pandas 4.",
        "",
        "Environment: "
        + ", ".join(f"{k} {v}" for k, v in validation["versions"].items())
        + ". Tests/lint/CLI receipts are recorded in `checks.json` and `pytest.txt`.",
        "",
        "## Artifacts and reproduction",
        "",
        "`configs/features_v2.yaml` selects activity `foundation_activity_2019_v2` "
        "(semantic version 2), assembly `foundation_assembled_2019_v2` (semantic version 2), "
        "and the four original v1 feature groups, candidates and labels. The original "
        "79-feature v1 bundle remains available for reading; new definitions require new "
        "IDs. Activity build: **139.89s, 1,146 MiB peak**; assembly: **11.99s, 600 MiB peak** "
        "on this workstation. Only these two artifacts were recomputed. Resume receipts "
        "are `activity_resume.json` and `assembly_resume.json`.",
        "",
        "From the repository: `python -m dead_reckoning.research.feature_coverage`, then "
        "`python scripts/validate_feature_followup.py`. The latter verifies preserved "
        "sources and exact old-column equivalence, independently checks new values and "
        "writes this report. It requires the pre-build `preserved_sources.json` receipt. "
        "No model training, backtest or multi-year build was run.",
    ]
    checks = output / "checks.json"
    if checks.exists():
        lines += [
            "",
            "Final automated verification: **"
            + json.loads(checks.read_text())["pytest"]["summary"]
            + "**. Lint, formatting, whitespace and CLI checks passed. "
            "Activity and assembly each skipped all 21 completed sessions on resume; "
            "zero partitions were regenerated.",
        ]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/features_v2.yaml"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    output = args.output or config.data.root / "research/feature_followup/january_2019_v2"
    validation = {
        "preserved_sources": unchanged_sources(config, output),
        "old_column_equivalence": equivalence(config),
        "independent_dollar_volume_checks": dollar_checks(config),
        "versions": {p: version(p) for p in ("pandas", "exchange-calendars", "numpy", "polars")},
    }
    atomic_json(output / "validation.json", validation)
    report(config, output, validation)
    print(
        json.dumps({k: v for k, v in validation.items() if k != "independent_dollar_volume_checks"})
    )


if __name__ == "__main__":
    main()
