"""Ingest commands; existing command names and options are preserved."""

import typer

from dead_reckoning.config import Config
from dead_reckoning.data.ingestion.assets import ingest_assets
from dead_reckoning.data.ingestion.bars import ingest_bars
from dead_reckoning.data.ingestion.manifest import Manifest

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


@app.command("assets")
def assets(ctx: typer.Context, refresh: bool = False):
    """Store all available U.S. equity assets, including inactive assets."""
    config: Config = ctx.obj
    with friendly_errors(), Manifest(config.data.root), client_for(config) as client:
        ingest_assets(config.data.root, client, refresh)


@app.command("daily-bars")
def daily_bars(
    ctx: typer.Context, end: EndOption, start: StartOption = None, symbols: SymbolsOption = None
):
    """Download broad daily SIP history, or an explicitly limited smoke subset."""
    config: Config = ctx.obj
    with friendly_errors():
        lower, upper = dates(config, start, end)
        selected = daily_symbols(config, symbols)
        with Manifest(config.data.root) as manifest, client_for(config) as client:
            print_result(
                "Daily bars",
                ingest_bars(config, manifest, client, "daily_bars", selected, lower, upper),
                lower,
                upper,
            )


@app.command("minute-bars")
def minute_bars(ctx: typer.Context, end: EndOption, start: StartOption = None):
    """Download full requested history for the automatically derived historical union."""
    config: Config = ctx.obj
    with friendly_errors():
        lower, upper = dates(config, start, end)
        with Manifest(config.data.root) as manifest, client_for(config) as client:
            download_minutes(config, manifest, client, lower, upper)
