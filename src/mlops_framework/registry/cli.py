"""``mlops registry ...`` commands."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Annotated

import typer

if TYPE_CHECKING:
    from mlops_framework.common.config import MlflowSettings

app = typer.Typer(
    help="Inspect the model registry and bootstrap the champion.", no_args_is_help=True
)


def _mlflow_settings() -> MlflowSettings:
    from mlops_framework.common.mlflow_env import prepare_mlflow_client_env

    prepare_mlflow_client_env()
    import mlflow

    from mlops_framework.common.config import Settings

    names = Settings().base.mlflow
    mlflow.set_tracking_uri(names.tracking_uri)
    return names


@app.command()
def show() -> None:
    """Versions, aliases and lineage tags of the registered model (JSON)."""
    from mlops_framework.registry.service import registry_overview

    names = _mlflow_settings()
    typer.echo(json.dumps(registry_overview(names.registered_model_name), indent=2))


@app.command("bootstrap-champion")
def bootstrap_champion_cmd(
    version: Annotated[str, typer.Option("--version", help="Model version to make champion.")],
    force: Annotated[
        bool, typer.Option("--force", help="Move the champion alias even if it is set.")
    ] = False,
) -> None:
    """One-off M2 action: set @champion on the initial model and store its reference MAE."""
    from mlops_framework.registry.service import ChampionExistsError, bootstrap_champion

    names = _mlflow_settings()
    try:
        result = bootstrap_champion(
            names.registered_model_name,
            version,
            champion_alias=names.champion_alias,
            challenger_alias=names.challenger_alias,
            force=force,
        )
    except ChampionExistsError as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(result, indent=2))
