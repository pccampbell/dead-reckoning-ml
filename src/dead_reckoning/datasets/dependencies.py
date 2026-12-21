"""Compact, read-only proofs of feature source requests and raw-file identities."""

from datetime import date, timedelta

import duckdb

from dead_reckoning.datasets.artifacts import digest


def request_digest(rows):
    unique = {(r["path"], r["symbol"]): r for r in rows}
    return digest([unique[k] for k in sorted(unique)])


def source_proof(dependency, symbols, day):
    chunks, queries = [], []
    if "current_minutes" in dependency:
        chunks.append(dependency["current_minutes"])
        days = [str(day)]
        for chunk in dependency.get("minute_lookback", []):
            chunks.append(chunk)
            days.append(str(chunk["day"]))
        queries.append({"dataset": "minute_bars", "days": sorted(days)})
    if "daily_lookback" in dependency:
        chunk = dependency["daily_lookback"]
        chunks.append(chunk)
        queries.append(
            {"dataset": "daily_bars", "lower": str(chunk["lower"]), "upper": str(chunk["upper"])}
        )
    files = {f[0]: f for chunk in chunks for f in chunk["files"]}
    return {
        "candidate_sha256": dependency["candidate_sha256"],
        "symbols": sorted(symbols),
        "queries": queries,
        "requests_sha256": request_digest([r for chunk in chunks for r in chunk["coverage"]]),
        "files": [files[k] for k in sorted(files)],
    }


def validate_source_proof(root, proof, candidate_sha256):
    if proof["candidate_sha256"] != candidate_sha256:
        raise ValueError("Stale feature candidate dependency")
    for relative, size, modified in proof["files"]:
        path = root / relative
        if not path.is_file() or (path.stat().st_size, path.stat().st_mtime_ns) != (size, modified):
            raise ValueError(f"Stale feature raw-file dependency: {relative}")
    rows = []
    with duckdb.connect(str(root / "metadata/ingestion.duckdb"), read_only=True) as db:
        for query in proof["queries"]:
            if "days" in query:
                days = [date.fromisoformat(d) for d in query["days"]]
                lower, upper = min(days), max(days) + timedelta(days=1)
                timeframe = "1Min"
            else:
                lower, upper = (
                    date.fromisoformat(query["lower"]),
                    date.fromisoformat(query["upper"]),
                )
                timeframe = "1Day"
            source = (
                db.sql(
                    """SELECT * FROM coverage WHERE status='complete' AND feed='sip'
                    AND adjustment='raw' AND dataset=$dataset
                    AND timeframe=$timeframe AND start_date < $upper AND end_date > $lower
                    AND symbol IN (SELECT unnest($symbols))""",
                    params={
                        "dataset": query["dataset"],
                        "symbols": proof["symbols"],
                        "timeframe": timeframe,
                        "lower": lower,
                        "upper": upper,
                    },
                )
                .pl()
                .to_dicts()
            )
            if "days" in query:
                rows.extend(
                    r
                    for r in source
                    if r["timeframe"] == "1Min"
                    and any(r["start_date"] <= day < r["end_date"] for day in days)
                )
            else:
                rows.extend(
                    r
                    for r in source
                    if r["timeframe"] == "1Day"
                    and r["start_date"] < upper
                    and r["end_date"] > lower
                )
    if request_digest(rows) != proof["requests_sha256"]:
        raise ValueError("Stale feature manifest dependency")
