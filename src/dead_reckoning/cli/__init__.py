"""CLI application registration; command groups and shared helpers live alongside it."""

import typer

from . import data, dataset, ingest, research, universe
from .common import main

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False)
app.callback()(main)
app.add_typer(ingest.app, name="ingest")
app.add_typer(universe.app, name="universe")
app.add_typer(data.app, name="data")
app.add_typer(research.app, name="research")
app.add_typer(dataset.app, name="dataset")
