"""``mlops profiling``: data-quality profile of ingested months."""

from __future__ import annotations

from typing import Annotated

import typer

app = typer.Typer(help="Data-quality profile of raw monthly batches.", no_args_is_help=True)


@app.callback()
def _group() -> None:
    """Data-quality profile of raw monthly batches."""


@app.command()
def run(
    start: Annotated[str, typer.Option("--from", help="First month, YYYY-MM.")],
    end: Annotated[str, typer.Option("--to", help="Last month (inclusive), YYYY-MM.")],
    out: Annotated[
        str, typer.Option("--out", help="Output directory for the JSON and Markdown files.")
    ] = "reports/profiling",
) -> None:
    """Profile the raw files of [--from, --to] and write JSON + Markdown."""
    from mlops_framework.common.config import load_base_config, load_data_contract
    from mlops_framework.common.months import month_range
    from mlops_framework.common.storage import DataStore
    from mlops_framework.profiling.profile import build_profile, write_profile

    months = month_range(start, end)
    if not months:
        raise typer.BadParameter(f"--to {end} is before --from {start}")
    cfg = load_base_config()
    contract = load_data_contract()
    profile = build_profile(DataStore.from_settings(cfg.storage), months, contract)
    json_path, md_path = write_profile(profile, out, contract)
    typer.echo(f"{len(months)} month(s), {profile.row_count:,} rows")
    for name, summary in profile.checks.items():
        typer.echo(f"  {name}: {summary.count:,} ({summary.share * 100:.2f}%)")
    typer.echo(f"wrote {json_path} and {md_path}")
