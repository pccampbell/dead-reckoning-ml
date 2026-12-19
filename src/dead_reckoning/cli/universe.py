"""Universe commands; existing command names and options are preserved."""

from datetime import date
from typing import Annotated

import typer

from dead_reckoning.config import Config
from dead_reckoning.data.ingestion.manifest import Manifest
from dead_reckoning.data.universe.liquidity import (
    build_universe,
)

from .common import client_for, friendly_errors

app = typer.Typer(no_args_is_help=True)


@app.command("build")
def build(ctx: typer.Context, start: str | None = None, end: str | None = None):
    """Persist point-in-time daily liquidity and its historical qualifying union."""
    config: Config = ctx.obj
    with friendly_errors(), Manifest(config.data.root) as manifest:
        _, meta = build_universe(
            config,
            manifest,
            date.fromisoformat(start) if start else None,
            date.fromisoformat(end) if end else None,
        )
        typer.echo(f"Historical universe: {meta['symbol_count']} symbols; {meta['criterion']}")


@app.command("reconcile")
def reconcile_universe(
    ctx: typer.Context,
    start: str | None = None,
    end: str | None = None,
    download_missing: Annotated[
        bool, typer.Option(help="Fetch only missing minute request intervals; needs credentials.")
    ] = False,
):
    """Rebuild prior-only ranks, compare unions, and optionally fill missing minute coverage."""
    from dead_reckoning.data.universe.reconciliation import reconcile_minutes

    config: Config = ctx.obj
    with friendly_errors(), Manifest(config.data.root) as manifest:
        folder, meta = build_universe(
            config,
            manifest,
            date.fromisoformat(start) if start else None,
            date.fromisoformat(end) if end else None,
        )
        result = reconcile_minutes(config, manifest, folder, meta)
        if download_missing and result["coverage_after"]["incomplete_symbols"]:
            with client_for(config) as client:
                result = reconcile_minutes(config, manifest, folder, meta, client=client)
        comparison = result["comparison"]
        typer.echo(
            f"Universe: {comparison['previous_count']:,} -> {comparison['corrected_count']:,}; "
            f"{comparison['unchanged']:,} unchanged, {comparison['newly_included']:,} added, "
            f"{comparison['no_longer_required']:,} no longer required."
        )
        coverage = result["coverage_after"]
        typer.echo(
            f"Minute request coverage: {coverage['complete_symbols']:,}/"
            f"{coverage['required_symbols']:,} complete; "
            f"{coverage['incomplete_symbols']:,} pending."
        )
        typer.echo(f"Comparison and coverage: {folder / 'reconciliation.json'}")
