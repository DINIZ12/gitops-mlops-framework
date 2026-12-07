"""``mlops validation`` commands."""

from __future__ import annotations

from typing import Annotated

import typer

app = typer.Typer(help="Validate monthly batches against the data contract (FR2).")


@app.callback()
def _callback() -> None:
    """Validate monthly batches against the data contract (FR2)."""


@app.command()
def run(
    month: Annotated[str | None, typer.Option("--month", help="One month, YYYY-MM.")] = None,
    start: Annotated[
        str | None, typer.Option("--from", help="First month of a range, YYYY-MM.")
    ] = None,
    end: Annotated[str | None, typer.Option("--to", help="Last month of a range, YYYY-MM.")] = None,
) -> None:
    """Validate and route one month or an inclusive range; exit 1 if any batch fails."""
    from mlops_framework.common.config import Settings
    from mlops_framework.common.months import Month, month_range
    from mlops_framework.common.storage import DataStore
    from mlops_framework.validation.pipeline import validate_month

    if month is not None and (start is not None or end is not None):
        raise typer.BadParameter("use either --month or --from/--to")
    if month is not None:
        months = [Month.parse(month)]
    elif start is not None and end is not None:
        months = month_range(start, end)
    else:
        raise typer.BadParameter("give --month, or both --from and --to")
    if not months:
        raise typer.BadParameter("--to is before --from")

    settings = Settings()
    store = DataStore.from_settings(settings.base.storage)
    contract = settings.contract

    typer.echo(f"{'month':<8} {'status':<6} {'rows':>7} {'joint_miss':>10}  routed_to   notes")
    failed = False
    for m in months:
        try:
            report = validate_month(m, store, contract)
        except FileNotFoundError as exc:
            failed = True
            typer.echo(f"{m!s:<8} {'error':<6} {'-':>7} {'-':>10}  {'-':<10}  {exc}")
            continue
        failed |= report.status == "fail"
        joint = f"{report.check('joint_missing').share:.2%}" if report.evaluated else "-"
        notes = "; ".join(
            [f"FAIL {n}" for n in report.failures] + [f"warn {n}" for n in report.warnings]
        )
        rows = "-" if report.row_count is None else str(report.row_count)
        typer.echo(
            f"{report.month:<8} {report.status:<6} {rows:>7} {joint:>10}  "
            f"{report.routed_to or '-':<10}  {notes or '-'}"
        )
    if failed:
        raise typer.Exit(code=1)
