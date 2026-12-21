"""Dataset commands; existing command names and options are preserved."""

from datetime import date
from typing import Annotated

import typer

from .common import friendly_errors

app = typer.Typer(no_args_is_help=True)


@app.command("candidates")
def dataset_candidates(
    ctx: typer.Context,
    start: str | None = None,
    end: str | None = None,
    output_id: str | None = None,
    rebuild: Annotated[
        bool, typer.Option(help="Replace partitions in this selected date range.")
    ] = False,
):
    """Generate policy-independent candidates offline; resume completed session partitions."""
    from dead_reckoning.datasets.candidates import build_candidates

    with friendly_errors():
        result = build_candidates(
            ctx.obj,
            date.fromisoformat(start) if start else None,
            date.fromisoformat(end) if end else None,
            output_id,
            rebuild,
        )
        typer.echo(
            f"Candidates {result['artifact_id']}: {result['rows']:,} total rows; "
            f"{result['built_partitions']} built, {result['skipped_partitions']} skipped; "
            f"{result['elapsed_seconds']:.1f}s."
        )


@app.command("labels")
def dataset_labels(
    ctx: typer.Context,
    candidate_id: Annotated[str, typer.Option(help="Existing candidate artifact identifier.")],
    start: str | None = None,
    end: str | None = None,
    policy: Annotated[
        list[str] | None, typer.Option(help="Repeat to share extraction across policies.")
    ] = None,
    fixed: Annotated[bool, typer.Option(help="Generate independent fixed-horizon targets.")] = True,
    fixed_only: bool = False,
    output_id: str | None = None,
    fixed_id: str | None = None,
    rebuild: Annotated[
        bool, typer.Option(help="Replace partitions in this selected date range.")
    ] = False,
):
    """Generate independent target artifacts without changing or rebuilding candidates."""
    from dead_reckoning.datasets.labels import build_labels

    with friendly_errors():
        if fixed_only and policy:
            raise ValueError("--fixed-only cannot be combined with --policy")
        results = build_labels(
            ctx.obj,
            candidate_id,
            date.fromisoformat(start) if start else None,
            date.fromisoformat(end) if end else None,
            [] if fixed_only else policy,
            fixed,
            output_id,
            fixed_id,
            rebuild,
        )
        for result in results:
            typer.echo(
                f"Labels {result['artifact_id']}: {result['rows']:,} total rows; "
                f"{result['built_partitions']} built, {result['skipped_partitions']} skipped; "
                f"{result['elapsed_seconds']:.1f}s."
            )


@app.command("status")
def dataset_state(ctx: typer.Context):
    """List candidate/target artifacts, covered dates and unfinished partitions."""
    from dead_reckoning.datasets.artifacts import dataset_status

    with friendly_errors():
        results = dataset_status(ctx.obj.data.root)
        typer.echo(f"Data root: {ctx.obj.data.root}")
        selection = ctx.obj.assembly
        selected = set()
        if selection:
            selected = {("candidates", selection.candidate_id)}
            selected.update(
                ("features", identifier) for identifier in selection.feature_ids.values()
            )
            selected.update(("labels", identifier) for identifier in selection.label_ids.values())
            if selection.output_id:
                selected.add(("assembled", selection.output_id))
            typer.echo("[selected] marks the exact artifact IDs pinned by assembly configuration.")
        for item in results:
            coverage = item["coverage"] or {}
            typer.echo(
                f"{'[selected] ' if (item['stage'], item['artifact_id']) in selected else ''}"
                f"{item['stage']}/{item['artifact_id']} ({item['kind']}): "
                f"{item['complete']} complete, {item['pending']} pending, "
                f"{item['missing_files']} missing files; "
                f"{coverage.get('rows', 0):,} rows "
                f"[{coverage.get('start')}, {coverage.get('end')})."
            )
        if not results:
            typer.echo("No dataset artifacts yet.")


@app.command("features")
def dataset_features(
    ctx: typer.Context,
    candidate_id: str | None = None,
    group: Annotated[
        list[str] | None, typer.Option(help="Repeat for independent feature groups.")
    ] = None,
    start: str | None = None,
    end: str | None = None,
    rebuild: bool = False,
):
    """Generate independently resumable features from completed historical observations."""
    from dead_reckoning.datasets.features import build_features

    with friendly_errors():
        results = build_features(
            ctx.obj,
            candidate_id,
            group,
            date.fromisoformat(start) if start else None,
            date.fromisoformat(end) if end else None,
            rebuild,
        )
        for result in results:
            typer.echo(
                f"Features {result['artifact_id']}: {result['rows']:,} rows; "
                f"{result['built_partitions']} built, {result['skipped_partitions']} skipped; "
                f"{result['elapsed_seconds']:.1f}s."
            )


@app.command("assemble")
def dataset_assemble(
    ctx: typer.Context,
    start: str | None = None,
    end: str | None = None,
    output_id: str | None = None,
    rebuild: bool = False,
):
    """Join the exact artifacts and model-feature allowlist pinned in assembly configuration."""
    from dead_reckoning.datasets.assembly import build_assembly

    with friendly_errors():
        result = build_assembly(
            ctx.obj,
            date.fromisoformat(start) if start else None,
            date.fromisoformat(end) if end else None,
            output_id,
            rebuild,
        )
        typer.echo(
            f"Assembled {result['artifact_id']}: {result['rows']:,} rows; "
            f"{result['built_partitions']} built, {result['skipped_partitions']} skipped; "
            f"{result['elapsed_seconds']:.1f}s."
        )
