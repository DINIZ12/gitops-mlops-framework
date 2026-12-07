"""Registry queries and the one-off champion bootstrap (brief section 7).

Only Sub-system 2 moves the ``champion`` alias in normal operation. At milestone M2,
:func:`bootstrap_champion` sets it explicitly for the initial model and stores the reference
MAE (the version's MAE on its validation month) and that month as version tags, which the
retraining rule of Eq. (12) needs later.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

#: Version tags written by the bootstrap.
REFERENCE_MAE_TAG = "reference_mae"
REFERENCE_MONTH_TAG = "reference_validation_month"


class ChampionExistsError(RuntimeError):
    """The champion alias is already set and ``force`` was not given."""


def registry_overview(name: str) -> dict[str, Any]:
    """Versions (newest first) with aliases and tags, plus the alias map."""
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    client = MlflowClient()
    try:
        model = client.get_registered_model(name)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        return {"name": name, "exists": False, "aliases": {}, "versions": []}
    versions = client.search_model_versions(f"name = '{name}'")
    rows = []
    for mv in sorted(versions, key=lambda v: int(v.version), reverse=True):
        rows.append(
            {
                "version": str(mv.version),
                "aliases": sorted(mv.aliases),
                "run_id": mv.run_id,
                "source": mv.source,
                "status": mv.status,
                "created": datetime.fromtimestamp(mv.creation_timestamp / 1000, UTC).isoformat(),
                "tags": dict(sorted(mv.tags.items())),
            }
        )
    return {
        "name": name,
        "exists": True,
        "aliases": {alias: str(v) for alias, v in sorted(model.aliases.items())},
        "versions": rows,
    }


def bootstrap_champion(
    name: str,
    version: str | int,
    *,
    champion_alias: str = "champion",
    challenger_alias: str = "challenger",
    force: bool = False,
) -> dict[str, Any]:
    """Set ``champion_alias`` on ``version`` and record its reference MAE and month.

    The reference MAE is the ``val_mae`` metric of the version's training run (its MAE on
    its validation month). If the challenger alias points at the same version it is removed,
    because that version is no longer a candidate.

    Raises:
        ChampionExistsError: a champion exists and ``force`` is false.
        ValueError: the version's run has no ``val_mae`` metric or no validation month tag.
    """
    from mlflow import MlflowClient

    from mlops_framework.training.tracking import version_by_alias

    client = MlflowClient()
    mv = client.get_model_version(name, str(version))
    current = version_by_alias(name, champion_alias)  # only "does not exist" gives None
    if current is not None and not force:
        raise ChampionExistsError(
            f"@{champion_alias} already points at version {current.version}; use --force to move it"
        )
    if not mv.run_id:
        raise ValueError(f"version {mv.version} has no training run")
    metrics = client.get_run(mv.run_id).data.metrics
    if "val_mae" not in metrics:
        raise ValueError(f"run {mv.run_id} has no val_mae metric")
    month = mv.tags.get("validation_month")
    if not month:
        raise ValueError(f"version {mv.version} has no validation_month tag")
    reference_mae = float(metrics["val_mae"])

    client.set_registered_model_alias(name, champion_alias, mv.version)
    client.set_model_version_tag(name, mv.version, REFERENCE_MAE_TAG, repr(reference_mae))
    client.set_model_version_tag(name, mv.version, REFERENCE_MONTH_TAG, month)
    client.set_model_version_tag(name, mv.version, "champion_set_by", "bootstrap-champion")
    client.set_model_version_tag(
        name, mv.version, "champion_set_at", datetime.now(UTC).isoformat(timespec="seconds")
    )
    removed_challenger = False
    if challenger_alias in mv.aliases:
        client.delete_registered_model_alias(name, challenger_alias)
        removed_challenger = True
    return {
        "name": name,
        "version": str(mv.version),
        "alias": champion_alias,
        "previous_champion": None if current is None else str(current.version),
        "reference_mae": reference_mae,
        "reference_validation_month": month,
        "removed_challenger_alias": removed_challenger,
    }
