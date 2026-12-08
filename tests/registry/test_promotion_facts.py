"""Registry facts for the promotion pull request, read from a real (SQLite) MLflow store."""

from __future__ import annotations

import json
from collections.abc import Callable

import pytest
from typer.testing import CliRunner

from mlops_framework.cli import app
from mlops_framework.promotion.service import PromotionError, version_facts
from mlops_framework.registry import bootstrap_champion

NAME = "nyc-green-duration"


def test_facts_of_a_challenger(add_version: Callable[..., str]) -> None:
    version = add_version(val_mae=4.25, month="2024-02")
    facts = version_facts(NAME, int(version), "challenger")
    assert facts.version == int(version)
    assert facts.challenger_mae == "4.25"  # from the run metric (no val_mae tag here)
    assert facts.validation_month == "2024-02"
    assert facts.run_id
    assert facts.aliases == ("challenger",)
    assert facts.champion_mae is None
    assert facts.baseline_mae is None


def test_facts_refuse_missing_version_and_non_challenger(
    add_version: Callable[..., str],
) -> None:
    version = add_version(val_mae=4.0)
    with pytest.raises(PromotionError, match="has no version 99"):
        version_facts(NAME, 99, "challenger")
    bootstrap_champion(NAME, version)  # removes @challenger from this version
    with pytest.raises(PromotionError, match="does not carry @challenger"):
        version_facts(NAME, int(version), "challenger")


def test_open_command_stops_before_github_without_challenger(
    add_version: Callable[..., str],
) -> None:
    add_version(val_mae=4.0)
    result = CliRunner().invoke(app, ["promotion", "open", "--version", "42"])
    assert result.exit_code == 1
    assert "has no version 42" in json.loads(result.stdout)["error"]
