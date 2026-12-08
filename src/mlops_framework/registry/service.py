"""Registry queries and the one-off champion bootstrap (brief section 7).

Only Sub-system 2 moves the ``champion`` alias in normal operation. At milestone M2,
:func:`bootstrap_champion` sets it explicitly for the initial model and stores the reference
MAE (the version's MAE on its validation month) and that month as version tags, which the
retraining rule of Eq. (12) needs later. At M3, :func:`promote_version` is the one function
that moves ``@champion`` (``mlops registry promote``, ``mlops promotion finalize`` and the
bootstrap): it publishes the reference data first, then writes the lineage tags.
"""

from __future__ import annotations

from collections.abc import Callable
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


#: Version tags written at promotion (decision D20/D23, report Section 3.2.3 step 5).
APPROVER_TAG = "approver"
PROMOTED_AT_TAG = "promoted_at"
PREVIOUS_CHAMPION_TAG = "previous_champion_version"
PROMOTION_PR_TAG = "promotion_pr"
RELEASE_RESULT_TAG = "release_result"

#: ``publish(version) -> result`` of ``mlops monitoring publish-reference`` (``key`` in it).
ReferencePublisher = Callable[[str], dict[str, Any]]


class PromotionRefusedError(RuntimeError):
    """The version may not become champion (missing, or neither challenger nor champion)."""


def _utc_now(now: datetime | None) -> str:
    return (now or datetime.now(UTC)).astimezone(UTC).isoformat(timespec="seconds")


def promote_version(
    name: str,
    version: str | int,
    *,
    approver: str,
    publish: ReferencePublisher | None,
    pr: int | None = None,
    champion_alias: str = "champion",
    challenger_alias: str = "challenger",
    require_challenger: bool = True,
    refuse_reverted: bool = False,
    extra_tags: dict[str, str] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Make ``version`` the champion: reference data first, then tags, then the alias.

    Order: (1) the version must exist and carry ``@challenger`` or already be the champion
    (``require_challenger=False`` lifts the first condition, for the bootstrap and for
    ``promotion finalize``, whose merged pull request proves the release; ``@challenger`` then
    stays where it is); with ``refuse_reverted`` a version tagged ``release_result=reverted``
    is refused (finalize: a release taken back must not become champion later); (2) its run
    must have ``val_mae`` and the version a ``validation_month`` tag; (3) ``publish`` writes
    the reference data (an exception leaves aliases and tags untouched); (4) the tags
    ``approver``, ``promoted_at``, ``previous_champion_version``, ``promotion_pr`` (when given),
    ``release_result=promoted``, ``reference_mae``, ``reference_validation_month``; (5)
    ``@champion`` moves to the version and ``@challenger`` is removed if it points at it.

    For the version that already is the champion no alias moves; missing tags and the
    reference data are repaired and the status is ``already_champion``. ``publish=None`` skips
    the reference data (library callers without a data store, e.g. tests of other components);
    the commands always pass a publisher.
    """
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    from mlops_framework.training.tracking import version_by_alias

    client = MlflowClient()
    try:
        mv = client.get_model_version(name, str(version))
    except MlflowException as exc:
        if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
            raise PromotionRefusedError(f"model {name} has no version {version}") from None
        raise
    number = str(mv.version)
    current = version_by_alias(name, champion_alias)  # only "does not exist" gives None
    already = current is not None and str(current.version) == number
    if require_challenger and not already and challenger_alias not in mv.aliases:
        raise PromotionRefusedError(
            f"version {number} of {name} carries neither @{challenger_alias} nor @{champion_alias}"
        )
    if refuse_reverted and mv.tags.get(RELEASE_RESULT_TAG) == "reverted":
        raise PromotionRefusedError(
            f"version {number} of {name} carries {RELEASE_RESULT_TAG}=reverted (revert pull "
            f"request #{mv.tags.get('revert_pr', '?')}); a release that was taken back does not "
            f"become champion"
        )
    # No value is invented: without its sources the version cannot become champion.
    if not mv.run_id:
        raise ValueError(f"version {number} has no training run, so reference_mae is unknown")
    metrics = client.get_run(mv.run_id).data.metrics
    if "val_mae" not in metrics:
        raise ValueError(
            f"version {number}: run {mv.run_id} has no val_mae metric, so reference_mae "
            f"cannot be written; refused"
        )
    month = mv.tags.get("validation_month")
    if not month:
        raise ValueError(
            f"version {number} has no validation_month tag, so reference_validation_month "
            f"cannot be written; refused"
        )
    reference_mae = float(metrics["val_mae"])

    reference = publish(number) if publish is not None else None

    previous = None if current is None else str(current.version)
    wanted = {
        APPROVER_TAG: approver,
        PROMOTED_AT_TAG: _utc_now(now),
        PREVIOUS_CHAMPION_TAG: previous or "none",
        RELEASE_RESULT_TAG: "promoted",
        **({PROMOTION_PR_TAG: str(pr)} if pr is not None else {}),
        **(extra_tags or {}),
    }
    if already:
        # Repair only: keep the record of the promotion that made it champion.
        wanted = {k: v for k, v in wanted.items() if not mv.tags.get(k)}
        previous = mv.tags.get(PREVIOUS_CHAMPION_TAG) or None
        if previous == "none":
            previous = None
    wanted[REFERENCE_MAE_TAG] = repr(reference_mae)
    wanted[REFERENCE_MONTH_TAG] = month
    for key, value in wanted.items():
        client.set_model_version_tag(name, number, key, value)
    if not already:
        client.set_registered_model_alias(name, champion_alias, number)
    removed_challenger = False
    if challenger_alias in mv.aliases:
        client.delete_registered_model_alias(name, challenger_alias)
        removed_challenger = True
    return {
        "status": "already_champion" if already else "promoted",
        "name": name,
        "version": number,
        "previous_champion_version": previous,
        "approver": approver if not already else mv.tags.get(APPROVER_TAG) or approver,
        "tags_written": wanted,
        "reference_key": reference.get("key") if reference else None,
        "reference_written": reference.get("written") if reference else None,
        "reference_mae": reference_mae,
        "reference_validation_month": month,
        "removed_challenger_alias": removed_challenger,
    }


def bootstrap_champion(
    name: str,
    version: str | int,
    *,
    champion_alias: str = "champion",
    challenger_alias: str = "challenger",
    force: bool = False,
    publish: ReferencePublisher | None = None,
) -> dict[str, Any]:
    """Set ``champion_alias`` on ``version`` and record its reference MAE and month.

    The one-off M2 action, now a call of :func:`promote_version` with approver ``bootstrap``
    (the command passes the reference publisher). The reference MAE is the ``val_mae`` metric
    of the version's training run (its MAE on its validation month). If the challenger alias
    points at the same version it is removed, because that version is no longer a candidate.

    Raises:
        ChampionExistsError: a champion exists and ``force`` is false.
        ValueError: the version's run has no ``val_mae`` metric or no validation month tag.
    """
    from mlflow import MlflowClient

    from mlops_framework.training.tracking import version_by_alias

    mv = MlflowClient().get_model_version(name, str(version))
    current = version_by_alias(name, champion_alias)  # only "does not exist" gives None
    if current is not None and not force:
        raise ChampionExistsError(
            f"@{champion_alias} already points at version {current.version}; use --force to move it"
        )
    stamp = _utc_now(None)
    result = promote_version(
        name,
        mv.version,
        approver="bootstrap",
        publish=publish,
        champion_alias=champion_alias,
        challenger_alias=challenger_alias,
        require_challenger=False,
        extra_tags={"champion_set_by": "bootstrap-champion", "champion_set_at": stamp},
    )
    if result["status"] == "already_champion":
        # --force on the champion itself: refresh the bootstrap record as before.
        client = MlflowClient()
        client.set_model_version_tag(name, str(mv.version), "champion_set_by", "bootstrap-champion")
        client.set_model_version_tag(name, str(mv.version), "champion_set_at", stamp)
    return {
        "name": name,
        "version": str(mv.version),
        "alias": champion_alias,
        "previous_champion": None if current is None else str(current.version),
        "reference_mae": result["reference_mae"],
        "reference_validation_month": result["reference_validation_month"],
        "removed_challenger_alias": result["removed_challenger_alias"],
        "approver": "bootstrap",
        "reference_key": result["reference_key"],
    }


def mark_reverted(
    name: str, version: str | int, *, revert_pr: int, now: datetime | None = None
) -> dict[str, str]:
    """Record a reverted release on ``version``: ``release_result=reverted``, ``revert_pr``,
    ``reverted_at``. Aliases are not touched (``@challenger`` stays)."""
    from mlflow import MlflowClient

    client = MlflowClient()
    mv = client.get_model_version(name, str(version))
    tags = {
        RELEASE_RESULT_TAG: "reverted",
        "revert_pr": str(revert_pr),
        "reverted_at": _utc_now(now),
    }
    for key, value in tags.items():
        client.set_model_version_tag(name, str(mv.version), key, value)
    return tags
