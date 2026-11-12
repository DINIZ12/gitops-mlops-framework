"""``mlops training ...`` commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(help="Train, evaluate and gate trip-duration models.", no_args_is_help=True)


def _emit(data: dict[str, object], output: Path | None) -> None:
    text = json.dumps(data, indent=2, ensure_ascii=False, default=str)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    typer.echo(text)


@app.command()
def run(
    batch: Annotated[str, typer.Option("--batch", help="Validation month t, YYYY-MM.")],
    seed: Annotated[int | None, typer.Option("--seed", help="Override the config seed.")] = None,
    no_register: Annotated[
        bool, typer.Option("--no-register", help="Never register, even if the gate passes.")
    ] = False,
    no_energy: Annotated[
        bool, typer.Option("--no-energy", help="Skip the CodeCarbon energy estimate.")
    ] = False,
    output: Annotated[
        Path | None, typer.Option("--output", help="Also write the summary JSON here.")
    ] = None,
) -> None:
    """Train batch t (window t-3..t-1), evaluate on t, apply the gate, log and register."""
    from mlops_framework.training.pipeline import train_batch

    summary = train_batch(batch, seed=seed, register=not no_register, energy=not no_energy)
    _emit(summary.to_dict(), output)


@app.command("evaluate")
def evaluate_cmd(
    version: Annotated[str, typer.Option("--version", help="Registered model version.")],
    month: Annotated[str, typer.Option("--month", help="Month to score, YYYY-MM.")],
    output: Annotated[
        Path | None, typer.Option("--output", help="Also write the result JSON here.")
    ] = None,
) -> None:
    """Score a registered version and its B0 offline on a month's feature table."""
    from mlops_framework.common.mlflow_env import prepare_mlflow_client_env

    prepare_mlflow_client_env()
    import mlflow

    from mlops_framework.common.config import Settings
    from mlops_framework.common.storage import DataStore
    from mlops_framework.training.offline import evaluate_version

    settings = Settings()
    mlflow.set_tracking_uri(settings.base.mlflow.tracking_uri)
    result = evaluate_version(
        settings.base.mlflow.registered_model_name,
        version,
        month,
        store=DataStore.from_settings(settings.base.storage),
        config=settings.training,
    )
    _emit(result, output)
