"""Shared CLI configuration, error handling and ingestion helpers."""

import logging
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Annotated

import duckdb
import polars as pl
import typer
from pydantic import ValidationError

from dead_reckoning.config import Config, Credentials, load_config, validate_range
from dead_reckoning.data.ingestion.assets import asset_symbols
from dead_reckoning.data.ingestion.bars import ingest_bars
from dead_reckoning.data.ingestion.manifest import Manifest
from dead_reckoning.data.providers.alpaca import AlpacaClient
from dead_reckoning.data.universe.liquidity import (
    build_universe,
    universe_symbols,
)

ConfigOption = Annotated[Path, typer.Option("--config", help="Non-secret YAML configuration.")]
StartOption = Annotated[str | None, typer.Option(help="YYYY-MM-DD; defaults to data.start_date.")]
EndOption = Annotated[str, typer.Option(help="Exclusive New York session date, YYYY-MM-DD.")]
SymbolsOption = Annotated[str | None, typer.Option(help="Optional daily subset, e.g. AAPL,MSFT.")]


@contextmanager
def friendly_errors():
    try:
        yield
    except (
        ValueError,
        OSError,
        RuntimeError,
        ValidationError,
        duckdb.Error,
        pl.exceptions.PolarsError,
    ) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc


def main(ctx: typer.Context, config: ConfigOption = Path("configs/data.yaml")):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S %z",
        force=True,
    )
    with friendly_errors():
        ctx.obj = load_config(config)


@contextmanager
def client_for(config: Config):
    client = AlpacaClient(Credentials(), config.ingestion)
    try:
        yield client
    finally:
        client.close()


def dates(config: Config, start: str | None, end: str) -> tuple[date, date]:
    lower = date.fromisoformat(start) if start else config.data.start_date
    upper = date.fromisoformat(end)
    validate_range(lower, upper)
    return lower, upper


def daily_symbols(config: Config, symbols: str | None) -> list[str]:
    if symbols is None:
        return asset_symbols(config.data.root)
    selected = sorted({symbol.strip().upper() for symbol in symbols.split(",") if symbol.strip()})
    if not selected:
        raise ValueError("--symbols must contain at least one symbol")
    return selected


def print_result(stage: str, result: dict, start: date, end: date) -> None:
    typer.echo(
        f"{stage} complete [{start}, {end}): "
        f"{result['batches']:,} new request batches; {result['rows']:,} new rows; "
        f"{result['skipped_symbols']:,} symbols already covered."
    )


def download_minutes(
    config: Config, manifest: Manifest, client: AlpacaClient, lower: date, upper: date
) -> None:
    folder, _ = build_universe(config, manifest, lower, upper)
    selected = universe_symbols(folder)
    if not selected:
        raise ValueError(
            "Historical universe is empty; ingest more daily history or check criteria"
        )
    print_result(
        "Minute bars",
        ingest_bars(config, manifest, client, "minute_bars", selected, lower, upper),
        lower,
        upper,
    )
