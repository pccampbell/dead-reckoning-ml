"""Data commands; existing command names and options are preserved."""

import logging
from datetime import date, timedelta
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic
from typing import Annotated

import typer

from dead_reckoning.config import Config
from dead_reckoning.data.ingestion.assets import asset_symbols, ingest_assets
from dead_reckoning.data.ingestion.bars import ingest_bars
from dead_reckoning.data.ingestion.manifest import Manifest, missing_intervals
from dead_reckoning.data.ingestion.smoke import SMOKE_END, SMOKE_START, SMOKE_SYMBOLS, run_smoke
from dead_reckoning.data.ingestion.validation import validate_data
from dead_reckoning.data.providers.alpaca import stock_bar_symbol
from dead_reckoning.data.universe.liquidity import (
    current_universe,
    universe_symbols,
)

from .common import (
    EndOption,
    StartOption,
    SymbolsOption,
    client_for,
    daily_symbols,
    dates,
    download_minutes,
    friendly_errors,
    print_result,
)

app = typer.Typer(no_args_is_help=True)


@app.command("bootstrap")
def bootstrap(
    ctx: typer.Context,
    end: EndOption,
    start: StartOption = None,
    symbols: SymbolsOption = None,
    refresh_assets: bool = False,
):
    """Assets -> daily bars -> historical universe -> minute bars, without manual steps."""
    config: Config = ctx.obj
    with friendly_errors():
        started = monotonic()
        lower, upper = dates(config, start, end)
        logging.info("Bootstrap starting [%s, %s); data root: %s", lower, upper, config.data.root)
        with Manifest(config.data.root) as manifest, client_for(config) as client:
            ingest_assets(config.data.root, client, refresh_assets)
            print_result(
                "Daily bars",
                ingest_bars(
                    config,
                    manifest,
                    client,
                    "daily_bars",
                    daily_symbols(config, symbols),
                    lower,
                    upper,
                ),
                lower,
                upper,
            )
            download_minutes(config, manifest, client, lower, upper)
        typer.echo(
            f"Bootstrap completed successfully for {lower} to {upper} (end exclusive). "
            "Assets, daily bars, historical universe, and minute bars are ready. "
            f"Elapsed: {timedelta(seconds=int(monotonic() - started))}."
        )
        typer.echo(f"Data root: {config.data.root}")


@app.command("smoke")
def smoke(ctx: typer.Context):
    """Run a small LIVE Alpaca check in a separate temporary data root; requires credentials."""
    with friendly_errors():
        config: Config = ctx.obj.model_copy(deep=True)
        config.data.root = Path(mkdtemp(prefix="dead-reckoning-smoke-"))
        typer.echo(f"Live smoke: {','.join(SMOKE_SYMBOLS)}, [{SMOKE_START}, {SMOKE_END})")
        typer.echo(f"Smoke data root: {config.data.root}")
        with Manifest(config.data.root) as manifest, client_for(config) as client:
            result = run_smoke(config, manifest, client)
        ctx.obj = config
        status(ctx)
        typer.echo(
            f"Live smoke passed: {result['daily_rows']:,} daily rows, "
            f"{result['minute_rows']:,} minute rows, "
            f"{result['universe_symbols']} universe symbols; "
            "rerun fetched zero bar batches."
        )


@app.command("validate")
def validate(
    ctx: typer.Context,
    full: Annotated[
        bool, typer.Option(help="Read every bar row; potentially hours of disk I/O.")
    ] = False,
    sample_files: Annotated[
        int, typer.Option(min=1, help="Nonempty files per dataset to scan.")
    ] = 3,
):
    """Check stored bars against the manifest; no API calls or repairs."""
    with friendly_errors():
        result = validate_data(ctx.obj.data.root, sample_files=sample_files, full=full)
    for summary in result["summaries"]:
        typer.echo(summary)
    for issue in result["issues"][:20]:
        typer.echo(f"FAIL: {issue}", err=True)
    if result["issues"]:
        typer.echo(
            f"Validation failed: {len(result['issues']):,} issues (first 20 shown).", err=True
        )
        raise typer.Exit(1)
    typer.echo(f"Validation passed ({'full row scan' if full else 'sampled row scan'}).")
    typer.echo("Checks storage integrity and bar consistency; cannot prove vendor completeness.")


@app.command("status")
def status(ctx: typer.Context):
    """Show stored request coverage, row counts, and pending universe symbols."""
    config: Config = ctx.obj
    with friendly_errors(), Manifest(config.data.root) as manifest:
        root = config.data.root
        typer.echo(f"Data root: {root}")
        snapshots = list((root / "raw/assets").glob("*.parquet"))
        typer.echo(
            f"Assets: {len(asset_symbols(root))} symbols in {len(snapshots)} snapshots"
            if snapshots
            else "Assets: pending"
        )
        for dataset, title in (("daily_bars", "Daily bars"), ("minute_bars", "Minute bars")):
            symbols, rows, start, end, empty = manifest.summary(dataset)
            typer.echo(
                f"{title}: {symbols} queried symbols; {rows:,} rows; "
                f"request envelope [{start}, {end}); {empty} empty symbol intervals"
            )
            if start and end:
                coverage = manifest.coverage(dataset)
                complete = sum(
                    not missing_intervals(start, end, intervals) for intervals in coverage.values()
                )
                typer.echo(f"  Fully covered over envelope: {complete}/{symbols} queried symbols")
        current = current_universe(root)
        if current:
            folder, meta = current
            from dead_reckoning.data.universe.liquidity import UNIVERSE_ALGORITHM

            stale = (
                meta.get("algorithm") != UNIVERSE_ALGORITHM
                or meta["daily_fingerprint"] != manifest.fingerprint("daily_bars")
                or any(
                    meta.get(key) != value for key, value in config.universe.model_dump().items()
                )
            )
            typer.echo(
                f"Historical universe: {meta['symbol_count']} symbols; {meta['criterion']}"
                + (" (stale; minute ingestion will rebuild)" if stale else "")
            )
            start, end = date.fromisoformat(meta["start"]), date.fromisoformat(meta["end"])
            coverage = manifest.coverage("minute_bars")
            selected = universe_symbols(folder)
            complete = sum(
                not missing_intervals(start, end, coverage.get(symbol, [])) for symbol in selected
            )
            typer.echo(
                f"  Minute coverage for union [{start}, {end}): "
                f"{complete} completed; {len(selected) - complete} pending symbols"
            )
        else:
            typer.echo("Historical universe: pending")
        unfinished_attempts = manifest.db.execute(
            "SELECT symbol FROM coverage WHERE status != 'complete'"
        ).fetchall()
        unfinished = sum(stock_bar_symbol(symbol) is not None for (symbol,) in unfinished_attempts)
        excluded = len(unfinished_attempts) - unfinished
        if excluded:
            typer.echo(f"Excluded reference-identifier attempts retained in manifest: {excluded}")
        typer.echo(f"Unfinished symbol intervals: {unfinished}; reruns fetch missing coverage only")
