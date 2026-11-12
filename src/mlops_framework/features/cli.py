"""``mlops features ...`` commands."""

from __future__ import annotations

import json
from typing import Annotated

import typer

app = typer.Typer(help="Build versioned feature tables.", no_args_is_help=True)


@app.command()
def build(
    month: Annotated[str | None, typer.Option("--month", help="One month, YYYY-MM.")] = None,
    start: Annotated[str | None, typer.Option("--from", help="First month, YYYY-MM.")] = None,
    end: Annotated[str | None, typer.Option("--to", help="Last month, YYYY-MM.")] = None,
) -> None:
    """Build the feature table of one month (--month) or a range (--from/--to)."""
    from mlops_framework.common.config import Settings
    from mlops_framework.common.months import Month, month_range
    from mlops_framework.common.storage import DataStore
    from mlops_framework.features.pipeline import features_month

    if month and (start or end):
        raise typer.BadParameter("use either --month or --from/--to")
    if month:
        months = [Month.parse(month)]
    elif start and end:
        months = month_range(start, end)
    else:
        raise typer.BadParameter("give --month, or both --from and --to")
    if not months:
        raise typer.BadParameter("--to is before --from")

    settings = Settings()
    store = DataStore.from_settings(settings.base.storage)
    for m in months:
        meta = features_month(m, store, contract=settings.contract)
        summary = {k: meta[k] for k in ("month", "rows_in", "rows_out", "retained_share")}
        typer.echo(json.dumps(summary))
