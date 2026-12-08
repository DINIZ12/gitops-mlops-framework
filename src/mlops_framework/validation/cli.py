"""``mlops validation`` commands."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Annotated, Any

import typer

if TYPE_CHECKING:
    from mlops_framework.validation.report import ValidationReport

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
    as_json: Annotated[
        bool, typer.Option("--json", help="Print one JSON document instead of the table.")
    ] = False,
    exit_zero_on_fail: Annotated[
        bool,
        typer.Option(
            "--exit-zero-on-fail",
            help="A batch that fails the contract (routed to quarantine) is an expected result: "
            "exit 0 (field contract_failed). A missing raw batch still exits 1.",
        ),
    ] = False,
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

    if not as_json:
        typer.echo(f"{'month':<8} {'status':<6} {'rows':>7} {'joint_miss':>10}  routed_to   notes")
    failed = errored = False
    results: list[dict[str, Any]] = []
    for m in months:
        try:
            report = validate_month(m, store, contract)
        except FileNotFoundError as exc:
            errored = True
            results.append({"month": str(m), "status": "error", "error": str(exc)})
            if not as_json:
                typer.echo(f"{m!s:<8} {'error':<6} {'-':>7} {'-':>10}  {'-':<10}  {exc}")
            continue
        failed |= report.status == "fail"
        results.append(month_document(report))
        if as_json:
            continue
        joint = f"{report.check('joint_missing').share:.2%}" if report.evaluated else "-"
        notes = "; ".join(
            [f"FAIL {n}" for n in report.failures] + [f"warn {n}" for n in report.warnings]
        )
        rows = "-" if report.row_count is None else str(report.row_count)
        typer.echo(
            f"{report.month:<8} {report.status:<6} {rows:>7} {joint:>10}  "
            f"{report.routed_to or '-':<10}  {notes or '-'}"
        )
    if as_json:
        typer.echo(
            json.dumps(
                {
                    "months": results,
                    "contract_failed": failed,
                    "error": errored,
                    "exit_zero_on_fail": exit_zero_on_fail,
                },
                indent=2,
            )
        )
    if errored or (failed and not exit_zero_on_fail):
        raise typer.Exit(code=1)


def month_document(report: ValidationReport) -> dict[str, Any]:
    """Summary of one validated month for ``--json``: the route and, for a failed batch, the
    reasons (every failed check with its observed value and limit, and the schema problems)."""
    reasons: list[dict[str, Any]] = [
        {
            "check": c.name,
            "kind": c.kind,
            "count": c.count,
            "share": c.share,
            "limit_on": c.limit_on,
            "fail_limit": c.fail,
            "detail": c.detail,
        }
        for c in report.checks
        if c.status == "fail"
    ]
    return {
        "month": report.month,
        "status": report.status,
        "contract_failed": report.status == "fail",
        "routed_to": report.routed_to,
        "contract_version": report.contract_version,
        "row_count": report.row_count,
        "evaluated": report.evaluated,
        "failures": report.failures,
        "warnings": report.warnings,
        "reasons": reasons,
        "schema_problems": [p.model_dump(mode="json") for p in report.schema_problems],
        "source_sha256": report.source_sha256,
        "output_keys": report.output_keys,
    }
