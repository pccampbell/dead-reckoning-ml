"""Research commands; existing command names and options are preserved."""

from pathlib import Path
from typing import Annotated

import typer

from dead_reckoning.config import load_config

from .common import (
    friendly_errors,
)

app = typer.Typer(no_args_is_help=True)


@app.command("labels")
def research_labels(
    ctx: typer.Context,
    study_config: Annotated[
        Path | None, typer.Option("--config", help="Study YAML override.")
    ] = None,
    smoke: Annotated[
        bool, typer.Option(help="Two calendar-spread sessions, at most 25 symbols.")
    ] = False,
    resume: Annotated[Path | None, typer.Option(help="Resume an identical run directory.")] = None,
):
    """Run offline pre-2024 exploratory minute-bar labeling and generate a research report."""
    with friendly_errors():
        config = load_config(study_config) if study_config else ctx.obj.model_copy(deep=True)
        if smoke:
            config.research.max_sessions = 2
            config.research.universe_size = min(25, config.research.universe_size)
        try:
            from dead_reckoning.research.study import run_study
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                'Install research dependencies: pip install -e ".[research]"'
            ) from exc
        output = run_study(config, resume)
        typer.echo(f"Label study report: {output / 'report.md'}")
