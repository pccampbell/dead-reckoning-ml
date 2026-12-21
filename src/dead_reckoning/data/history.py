"""Bounded local historical extraction shared by research and datasets."""

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import duckdb
import polars as pl

from dead_reckoning.data.storage.parquet import read_metadata


def read_universe(db, path, start, end, size):
    """Read and index one bounded universe range rather than filtering it per session."""
    frame = db.sql(
        """SELECT * FROM read_parquet($path) WHERE date >= $start AND date < $end
            AND liquidity_rank <= $size ORDER BY date, liquidity_rank""",
        params={"path": str(path), "start": start, "end": end, "size": size},
    ).pl()
    return {part["date"][0]: part for part in frame.partition_by("date", maintain_order=True)}


@dataclass
class MinutePlan:
    paths: list[str]
    provenance: dict


class HistoricalAccess:
    """Run-scoped manifest index, source checks and bounded regular-session reads.

    Callers provide point-in-time symbol membership per session. The same reader
    can supply OHLCV columns to future independent feature groups. Nothing is
    persisted, and input files must remain immutable for the duration of a run.
    """

    def __init__(
        self,
        root,
        schedule,
        symbols_by_day,
        batch="daily",
        max_batch_rows=1_000_000,
        coverage=None,
        allow_missing_coverage=False,
    ):
        if batch not in {"daily", "weekly", "monthly"} or max_batch_rows < 1:
            raise ValueError("Invalid historical extraction batch or row limit")
        self.root, self.schedule, self.symbols = root, schedule, symbols_by_day
        self.batch, self.max_batch_rows = batch, max_batch_rows
        self.allow_missing_coverage = allow_missing_coverage
        lower, upper = schedule[0]["session_date"], schedule[-1]["session_date"] + timedelta(days=1)
        self.coverage = coverage if coverage is not None else minute_inventory(root, lower, upper)
        self.by_symbol = {}
        for row in self.coverage.to_dicts():
            self.by_symbol.setdefault(row["symbol"], []).append(row)
        self.plans, self.files = {}, {}
        self.extraction_stats = {"queries": 0, "rows": 0, "max_batch_rows": 0, "max_frame_bytes": 0}

    def plan(self, day):
        if day in self.plans:
            return self.plans[day]
        rows, missing = [], []
        for symbol in sorted(self.symbols[day]):
            selected = [
                r for r in self.by_symbol.get(symbol, []) if r["start_date"] <= day < r["end_date"]
            ]
            if not selected:
                missing.append(symbol)
            rows.extend(selected)
        if missing and not self.allow_missing_coverage:
            raise ValueError(
                f"Minute manifest missing {len(missing)} symbols on {day}: {missing[:5]}"
            )
        frame = pl.from_dicts(rows, schema=self.coverage.schema).sort(["path", "symbol"])
        paths = [str(self.root / p) for p in frame["path"].unique().sort()]
        files = []
        for path in paths:
            if path not in self.files:
                source = Path(path)
                if not source.is_file():
                    raise ValueError(f"Manifest references missing minute files on {day}")
                metadata = read_metadata(source)
                if any(
                    metadata.get(k) != v
                    for k, v in {
                        "feed": "sip",
                        "adjustment": "raw",
                        "asof": "-",
                        "timeframe": "1Min",
                    }.items()
                ):
                    raise ValueError(f"Unexpected minute data conventions in {path}")
                stat = source.stat()
                self.files[path] = (
                    str(source.relative_to(self.root)),
                    stat.st_size,
                    stat.st_mtime_ns,
                )
            files.append(self.files[path])
        provenance = {"coverage": frame.to_dicts(), "files": files}
        if self.allow_missing_coverage:
            provenance["missing_symbols"] = missing
        result = MinutePlan(paths, provenance)
        self.plans[day] = result
        return result

    def batches(self, schedule):
        groups, current, key, rows = [], [], None, 0
        for session in schedule:
            day = session["session_date"]
            group_key = (
                day
                if self.batch == "daily"
                else day.isocalendar()[:2]
                if self.batch == "weekly"
                else (day.year, day.month)
            )
            expected = int((session["close"] - session["open"]).total_seconds() / 60) * len(
                self.symbols[day]
            )
            if current and (group_key != key or rows + expected > self.max_batch_rows):
                groups.append(current)
                current, rows = [], 0
            current.append(session)
            key, rows = group_key, rows + expected
        if current:
            groups.append(current)
        return groups

    def read_batch(self, db, group, columns=None):
        columns = columns or ["symbol", "timestamp", "open", "high", "low", "close"]
        allowed = {
            "symbol",
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "trade_count",
            "vwap",
        }
        if not {"symbol", "timestamp"}.issubset(columns) or set(columns) - allowed:
            raise ValueError(
                "Historical columns must include symbol/timestamp and valid raw fields"
            )
        paths = sorted({p for s in group for p in self.plan(s["session_date"]).paths})
        if not paths:
            from dead_reckoning.data.providers.alpaca import BAR_SCHEMA

            return pl.DataFrame(schema={"session_date": pl.Date, **BAR_SCHEMA}).select(
                "session_date", *columns
            )
        if len(group) == 1:
            session = group[0]
            frame = read_minutes(
                db,
                paths,
                self.symbols[session["session_date"]],
                session["open"],
                session["close"],
                columns=columns,
                row_limit=self.max_batch_rows + 1,
            ).with_columns(pl.lit(session["session_date"]).alias("session_date"))
            frame = frame.select("session_date", *columns)
            self.extraction_stats["queries"] += 1
            self.extraction_stats["max_frame_bytes"] = max(
                self.extraction_stats["max_frame_bytes"],
                frame.estimated_size(),
            )
            return frame
        windows = pl.DataFrame(group).rename({"open": "opening", "close": "closing"})
        members = pl.DataFrame(
            [
                {"session_date": s["session_date"], "symbol": symbol}
                for s in group
                for symbol in sorted(self.symbols[s["session_date"]])
            ]
        )
        db.register("historical_windows", windows.to_arrow())
        db.register("historical_members", members.to_arrow())
        fields = ", ".join(f'b."{name}"' for name in columns)
        frame = db.sql(
            f"""SELECT w.session_date, {fields}
                FROM read_parquet($paths, hive_partitioning=false) b
                JOIN historical_windows w ON b.timestamp >= w.opening AND b.timestamp < w.closing
                JOIN historical_members m ON m.session_date=w.session_date AND m.symbol=b.symbol
                WHERE b.timestamp >= $opening AND b.timestamp < $closing
                    AND b.symbol IN (SELECT DISTINCT symbol FROM historical_members)
                ORDER BY w.session_date, b.symbol, b.timestamp LIMIT $limit""",
            params={
                "paths": paths,
                "opening": group[0]["open"],
                "closing": group[-1]["close"],
                "limit": self.max_batch_rows + 1,
            },
        ).pl()
        self.extraction_stats["queries"] += 1
        self.extraction_stats["max_frame_bytes"] = max(
            self.extraction_stats["max_frame_bytes"],
            frame.estimated_size(),
        )
        return frame

    def iter_sessions(self, db, schedule=None, columns=None):
        def read(group):
            frame = self.read_batch(db, group, columns)
            if frame.height > self.max_batch_rows:
                if len(group) == 1:
                    raise ValueError(
                        "One session exceeds max_batch_rows; increase the configured limit"
                    )
                middle = len(group) // 2
                del frame
                yield from read(group[:middle])
                yield from read(group[middle:])
                return
            self.extraction_stats["rows"] += frame.height
            self.extraction_stats["max_batch_rows"] = max(
                self.extraction_stats["max_batch_rows"], frame.height
            )
            parts = {
                p["session_date"][0]: p.drop("session_date")
                for p in frame.partition_by("session_date", maintain_order=True)
            }
            empty = frame.drop("session_date").head(0)
            for session in group:
                yield session, parts.get(session["session_date"], empty)

        for group in self.batches(self.schedule if schedule is None else schedule):
            yield from read(group)


def minute_inventory(root: Path, start, end) -> pl.DataFrame:
    """Read only relevant completed minute-request coverage, without touching a provider."""
    path = root / "metadata/ingestion.duckdb"
    if not path.is_file():
        raise ValueError("No ingestion manifest; dataset generation never downloads data")
    with duckdb.connect(str(path), read_only=True) as db:
        return db.sql(
            """
            SELECT * FROM coverage WHERE status='complete' AND dataset='minute_bars'
                AND timeframe='1Min' AND feed='sip' AND adjustment='raw'
                AND start_date < $end AND end_date > $start ORDER BY path, symbol
            """,
            params={"start": start, "end": end},
        ).pl()


def inventory(root: Path, sessions: pl.DataFrame) -> tuple[pl.DataFrame, list[str], dict]:
    path = root / "metadata/ingestion.duckdb"
    if not path.is_file():
        raise ValueError("No ingestion manifest; ingest historical data first")
    with duckdb.connect(str(path), read_only=True) as db:
        coverage = db.sql(
            """
            SELECT * FROM coverage WHERE status='complete' AND feed='sip' AND adjustment='raw'
                AND start_date <= $last
                AND (dataset='daily_bars' OR end_date > $first)
        """,
            params={"first": min(sessions["date"]), "last": max(sessions["date"])},
        ).pl()
    end = max(sessions["date"]) + timedelta(days=1)
    daily = (
        coverage.filter((pl.col("dataset") == "daily_bars") & (pl.col("start_date") < end))["path"]
        .unique()
        .sort()
        .to_list()
    )
    if not daily:
        raise ValueError("No historical daily Parquet files in manifest")
    import hashlib

    signature = hashlib.sha256(
        coverage.sort(["path", "symbol"]).hash_rows(seed=42).to_numpy().tobytes()
    ).hexdigest()
    return coverage, [str(root / p) for p in daily], {"manifest_fingerprint": signature}


def minute_paths(coverage: pl.DataFrame, root: Path, day, symbols: list[str]):
    rows = coverage.filter(
        (pl.col("dataset") == "minute_bars")
        & pl.col("symbol").is_in(symbols)
        & (pl.col("start_date") <= day)
        & (pl.col("end_date") > day)
    )
    missing = sorted(set(symbols) - set(rows["symbol"]))
    if missing:
        raise ValueError(f"Minute manifest missing {len(missing)} symbols on {day}: {missing[:5]}")
    paths = [str(root / p) for p in rows["path"].unique().sort()]
    if any(not Path(p).is_file() for p in paths):
        raise ValueError(f"Manifest references missing minute files on {day}")
    return paths


def read_minutes(
    db, paths, symbols, opening, closing, columns=None, row_limit=None
) -> pl.DataFrame:
    columns = columns or ["symbol", "timestamp", "open", "high", "low", "close"]
    allowed = {
        "symbol",
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "trade_count",
        "vwap",
    }
    if not {"symbol", "timestamp"}.issubset(columns) or set(columns) - allowed:
        raise ValueError("Invalid historical columns")
    selected = ", ".join(f'"{name}"' for name in columns)
    limit = f" LIMIT {int(row_limit)}" if row_limit is not None else ""
    return db.sql(
        f"""
        SELECT {selected}
        FROM read_parquet($paths, hive_partitioning=false)
        WHERE symbol IN (SELECT unnest($symbols)) AND timestamp >= $opening AND timestamp < $closing
        ORDER BY symbol, timestamp
        """
        + limit,
        params={"paths": paths, "symbols": symbols, "opening": opening, "closing": closing},
    ).pl()


def read_daily_history(db, root, symbols, schedule, row_limit):
    """Bounded daily lookback independent of universe membership; no source mutation."""
    lower, upper = schedule[0]["session_date"], schedule[-1]["session_date"] + timedelta(days=1)
    with duckdb.connect(str(root / "metadata/ingestion.duckdb"), read_only=True) as manifest:
        coverage = manifest.sql(
            """SELECT * FROM coverage WHERE status='complete' AND dataset='daily_bars'
                AND timeframe='1Day' AND feed='sip' AND adjustment='raw'
                AND start_date < $end AND end_date > $start
                AND symbol IN (SELECT unnest($symbols)) ORDER BY path,symbol""",
            params={"start": lower, "end": upper, "symbols": symbols},
        ).pl()
    paths = [root / p for p in coverage["path"].unique().sort()]
    files = []
    for path in paths:
        if not path.is_file():
            raise ValueError(f"Manifest references missing daily file: {path}")
        metadata = read_metadata(path)
        if any(
            metadata.get(k) != v
            for k, v in {
                "feed": "sip",
                "adjustment": "raw",
                "asof": "-",
                "timeframe": "1Day",
            }.items()
        ):
            raise ValueError(f"Unexpected daily data conventions: {path}")
        stat = path.stat()
        files.append((str(path.relative_to(root)), stat.st_size, stat.st_mtime_ns))
    schema = {
        "symbol": pl.String,
        "session_date": pl.Date,
        **{k: pl.Float64 for k in ("open", "high", "low", "close", "volume")},
    }
    if paths:
        frame = db.sql(
            """SELECT symbol,CAST(timezone('America/New_York',timestamp) AS DATE) AS session_date,
                open,high,low,close,volume FROM read_parquet($paths,hive_partitioning=false)
                WHERE symbol IN (SELECT unnest($symbols)) AND session_date >= $start
                    AND session_date < $end ORDER BY symbol,session_date LIMIT $limit""",
            params={
                "paths": [str(p) for p in paths],
                "symbols": symbols,
                "start": lower,
                "end": upper,
                "limit": row_limit + 1,
            },
        ).pl()
        if frame.height > row_limit:
            raise ValueError("Daily history exceeds max_batch_rows")
        if frame.select(pl.struct("symbol", "session_date").n_unique()).item() != frame.height:
            raise ValueError("Duplicate daily symbol/session keys")
    else:
        frame = pl.DataFrame(schema=schema)
    return frame, {"coverage": coverage.to_dicts(), "files": files}
