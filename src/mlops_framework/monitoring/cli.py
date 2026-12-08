"""``mlops monitoring ...`` commands (stdout: one JSON document; logs on stderr)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(
    help="Reference data, daily input drift and monthly performance of the champion.",
    no_args_is_help=True,
)

_NO_ENERGY = typer.Option("--no-energy", help="Skip the CodeCarbon energy estimate.")
_OUTPUT = typer.Option("--output", help="Also write the result JSON here.")


def _emit(data: dict[str, object], output: Path | None = None) -> None:
    text = json.dumps(data, indent=2, ensure_ascii=False, default=str)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    typer.echo(text)


@app.command("publish-reference")
def publish_reference_cmd(
    version: Annotated[int, typer.Option("--version", min=1, help="Registered model version.")],
) -> None:
    """Write the reference data of a model version (its training window, monitored features)."""
    from mlops_framework.common.config import Settings
    from mlops_framework.common.storage import DataStore
    from mlops_framework.monitoring.reference import publish_reference_for_version
    from mlops_framework.monitoring.runs import configure_tracking

    settings = Settings()
    configure_tracking(settings)
    result = publish_reference_for_version(
        version,
        store=DataStore.from_settings(settings.base.storage),
        model=settings.base.mlflow.registered_model_name,
        features=settings.monitoring.drift.features,
    )
    _emit(result)


@app.command()
def drift(
    day: Annotated[
        str, typer.Option("--date", help="Day d, YYYY-MM-DD (window: the days before).")
    ],
    no_energy: Annotated[bool, _NO_ENERGY] = False,
    output: Annotated[Path | None, _OUTPUT] = None,
) -> None:
    """Daily drift of the monitored inputs against the champion's reference data."""
    from mlops_framework.monitoring.drift import parse_day
    from mlops_framework.monitoring.runs import run_drift

    try:
        parse_day(day)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--date") from exc
    _emit(run_drift(day, energy=not no_energy), output)


@app.command()
def performance(
    month: Annotated[str, typer.Option("--month", help="Labelled month, YYYY-MM.")],
    no_energy: Annotated[bool, _NO_ENERGY] = False,
    output: Annotated[Path | None, _OUTPUT] = None,
) -> None:
    """Champion MAE on a labelled month (Eq. 12 condition) and the online error of the log."""
    from mlops_framework.common.months import Month
    from mlops_framework.monitoring.runs import run_performance

    try:
        Month.parse(month)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--month") from exc
    _emit(run_performance(month, energy=not no_energy), output)


@app.command()
def plan(
    day: Annotated[str, typer.Option("--date", help="Day of the monitoring run, YYYY-MM-DD.")],
) -> None:
    """What a monitoring run of this day has to do (reads only; no MLflow run, no metrics)."""
    from mlops_framework.monitoring.drift import parse_day
    from mlops_framework.monitoring.plan import run_plan

    try:
        parse_day(day)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--date") from exc
    _emit(run_plan(day))


@app.command()
def health() -> None:
    """Model API /ready and /version against the registry's champion (always exit 0 for a
    status; gauges to the Pushgateway job mlops_monitoring_health)."""
    from mlops_framework.monitoring.health import run_health

    _emit(run_health())
