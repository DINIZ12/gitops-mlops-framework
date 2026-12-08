"""``mlops registry ...`` commands."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Annotated

import typer

if TYPE_CHECKING:
    from mlops_framework.common.config import MlflowSettings
    from mlops_framework.registry.service import ReferencePublisher

app = typer.Typer(
    help="Inspect the model registry, bootstrap and promote the champion.", no_args_is_help=True
)


def _mlflow_settings() -> MlflowSettings:
    from mlops_framework.common.mlflow_env import prepare_mlflow_client_env

    prepare_mlflow_client_env()
    import mlflow

    from mlops_framework.common.config import Settings

    names = Settings().base.mlflow
    mlflow.set_tracking_uri(names.tracking_uri)
    return names


def reference_publisher() -> ReferencePublisher:
    """``publish(version)`` of ``mlops monitoring publish-reference`` (tests replace it)."""
    from mlops_framework.common.config import Settings
    from mlops_framework.common.storage import DataStore
    from mlops_framework.monitoring.reference import publish_reference_for_version

    settings = Settings()
    store = DataStore.from_settings(settings.base.storage)

    def publish(version: str) -> dict[str, object]:
        return publish_reference_for_version(
            version,
            store=store,
            model=settings.base.mlflow.registered_model_name,
            features=settings.monitoring.drift.features,
        )

    return publish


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
    """One-off M2 action: set @champion on the initial model, store its reference MAE and data."""
    from mlops_framework.registry.service import ChampionExistsError, bootstrap_champion

    names = _mlflow_settings()
    try:
        result = bootstrap_champion(
            names.registered_model_name,
            version,
            champion_alias=names.champion_alias,
            challenger_alias=names.challenger_alias,
            force=force,
            publish=reference_publisher(),
        )
    except ChampionExistsError as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(result, indent=2))


@app.command("promote")
def promote_cmd(
    version: Annotated[int, typer.Option("--version", min=1, help="Model version to promote.")],
    approver: Annotated[str, typer.Option("--approver", help="Who approved the promotion.")],
    pr: Annotated[
        int | None, typer.Option("--pr", help="Number of the merged promotion pull request.")
    ] = None,
) -> None:
    """Make VERSION the champion: reference data, lineage tags, then the @champion alias."""
    from mlops_framework.registry.service import PromotionRefusedError, promote_version

    names = _mlflow_settings()
    try:
        result = promote_version(
            names.registered_model_name,
            version,
            approver=approver,
            pr=pr,
            publish=reference_publisher(),
            champion_alias=names.champion_alias,
            challenger_alias=names.challenger_alias,
        )
    except (PromotionRefusedError, ValueError, FileNotFoundError) as exc:
        typer.echo(json.dumps({"status": "error", "version": str(version), "error": str(exc)}))
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(result, indent=2))
