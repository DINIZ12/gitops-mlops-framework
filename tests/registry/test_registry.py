"""``mlops registry show`` / ``bootstrap-champion`` and the service functions behind them."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest
from mlflow import MlflowClient
from typer.testing import CliRunner

from mlops_framework.cli import app
from mlops_framework.registry import (
    REFERENCE_MAE_TAG,
    REFERENCE_MONTH_TAG,
    ChampionExistsError,
    bootstrap_champion,
    registry_overview,
)

NAME = "nyc-green-duration"
runner = CliRunner()


def test_overview_of_missing_model(registry_uri: str) -> None:
    assert registry_overview(NAME) == {"name": NAME, "exists": False, "aliases": {}, "versions": []}


def test_bootstrap_sets_champion_and_reference(add_version: Callable[..., str]) -> None:
    version = add_version(val_mae=4.25, month="2023-12")
    result = bootstrap_champion(NAME, version)
    assert result["reference_mae"] == 4.25
    assert result["reference_validation_month"] == "2023-12"
    assert result["previous_champion"] is None
    assert result["removed_challenger_alias"] is True
    client = MlflowClient()
    mv = client.get_model_version_by_alias(NAME, "champion")
    assert str(mv.version) == version
    assert float(mv.tags[REFERENCE_MAE_TAG]) == 4.25
    assert mv.tags[REFERENCE_MONTH_TAG] == "2023-12"
    assert "challenger" not in mv.aliases


def test_bootstrap_refuses_to_move_champion_without_force(
    add_version: Callable[..., str],
) -> None:
    first, second = add_version(val_mae=5.0), add_version(val_mae=4.0)
    bootstrap_champion(NAME, first)
    with pytest.raises(ChampionExistsError, match=f"version {first}"):
        bootstrap_champion(NAME, second)
    result = bootstrap_champion(NAME, second, force=True)
    assert result["previous_champion"] == first
    overview = registry_overview(NAME)
    assert overview["aliases"]["champion"] == second
    assert [v["version"] for v in overview["versions"]] == [second, first]


def test_bootstrap_needs_val_mae_and_validation_month(add_version: Callable[..., str]) -> None:
    without_metric = add_version(val_mae=None)
    with pytest.raises(ValueError, match="val_mae"):
        bootstrap_champion(NAME, without_metric)
    without_month = add_version()
    MlflowClient().delete_model_version_tag(NAME, without_month, "validation_month")
    with pytest.raises(ValueError, match="validation_month"):
        bootstrap_champion(NAME, without_month)
    assert registry_overview(NAME)["aliases"].get("champion") is None


def test_cli_show_and_bootstrap(add_version: Callable[..., str], fake_publisher: Any) -> None:
    version = add_version(val_mae=3.5, month="2023-12")
    shown = runner.invoke(app, ["registry", "show"])
    assert shown.exit_code == 0, shown.output
    data = json.loads(shown.stdout)
    assert data["aliases"] == {"challenger": version}
    assert data["versions"][0]["tags"]["validation_month"] == "2023-12"

    boot = runner.invoke(app, ["registry", "bootstrap-champion", "--version", version])
    assert boot.exit_code == 0, boot.output
    assert json.loads(boot.stdout)["reference_mae"] == 3.5
    assert json.loads(boot.stdout)["reference_key"] == f"{NAME}/v{version}/reference.parquet"
    assert fake_publisher.calls == [version]  # the bootstrap now publishes the reference data
    assert MlflowClient().get_model_version(NAME, version).tags["approver"] == "bootstrap"

    again = runner.invoke(app, ["registry", "bootstrap-champion", "--version", version])
    assert again.exit_code == 1
    assert "refused" in again.stderr
    forced = runner.invoke(app, ["registry", "bootstrap-champion", "--version", version, "--force"])
    assert forced.exit_code == 0, forced.output


def test_alias_lookup_distinguishes_not_found_from_failure(
    add_version: Callable[..., str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails on the old code: every MlflowException gave None (and bootstrap moved @champion)."""
    from mlflow.exceptions import MlflowException
    from mlflow.protos.databricks_pb2 import INTERNAL_ERROR

    from mlops_framework.training.tracking import version_by_alias

    assert version_by_alias("no-such-model", "champion") is None  # model does not exist
    version = add_version()
    assert version_by_alias(NAME, "champion") is None  # model exists, alias does not
    assert str(version_by_alias(NAME, "challenger").version) == version  # type: ignore[union-attr]

    def down(self: object, name: str) -> object:
        raise MlflowException("registry is down", error_code=INTERNAL_ERROR)

    with monkeypatch.context() as mp:
        mp.setattr(MlflowClient, "get_registered_model", down)
        with pytest.raises(MlflowException, match="registry is down"):
            version_by_alias(NAME, "champion")
        with pytest.raises(MlflowException, match="registry is down"):
            bootstrap_champion(NAME, version)
        with pytest.raises(MlflowException, match="registry is down"):
            registry_overview(NAME)
    assert "champion" not in registry_overview(NAME)["aliases"]  # nothing was set
