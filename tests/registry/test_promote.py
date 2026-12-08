"""``mlops registry promote`` and :func:`promote_version` (decision D20, Section 3.2.3 step 5)."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pytest
from mlflow import MlflowClient
from typer.testing import CliRunner

from mlops_framework.cli import app
from mlops_framework.registry import PromotionRefusedError, promote_version, registry_overview
from mlops_framework.registry.service import mark_reverted

NAME = "nyc-green-duration"
runner = CliRunner()
NOW = datetime(2026, 12, 8, 10, 30, tzinfo=UTC)


def tags(version: str) -> dict[str, str]:
    return dict(MlflowClient().get_model_version(NAME, version).tags)


def test_promote_publishes_reference_then_tags_then_alias(
    add_version: Callable[..., str], fake_publisher: Any
) -> None:
    first = add_version(val_mae=4.0, month="2023-12")
    promote_version(NAME, first, approver="bootstrap", publish=fake_publisher)
    second = add_version(val_mae=3.25, month="2024-01")
    result = promote_version(
        NAME, second, approver="DINIZ12", pr=42, publish=fake_publisher, now=NOW
    )
    assert result["status"] == "promoted"
    assert result["version"] == second
    assert result["previous_champion_version"] == first
    assert result["approver"] == "DINIZ12"
    assert result["reference_key"] == f"{NAME}/v{second}/reference.parquet"
    assert result["removed_challenger_alias"] is True
    assert fake_publisher.calls == [first, second]
    written = tags(second)
    expected = {
        "approver": "DINIZ12",
        "promoted_at": "2026-12-08T10:30:00+00:00",
        "previous_champion_version": first,
        "promotion_pr": "42",
        "release_result": "promoted",
        "reference_mae": "3.25",
        "reference_validation_month": "2024-01",
    }
    assert {k: written[k] for k in expected} == expected
    assert result["tags_written"] == expected
    assert registry_overview(NAME)["aliases"] == {"champion": second}


def test_failed_reference_publication_moves_nothing(
    add_version: Callable[..., str], fake_publisher: Any
) -> None:
    version = add_version()
    before = tags(version)
    fake_publisher.error = FileNotFoundError("no feature table for 2023-11")
    with pytest.raises(FileNotFoundError, match="2023-11"):
        promote_version(NAME, version, approver="DINIZ12", publish=fake_publisher)
    assert tags(version) == before
    assert registry_overview(NAME)["aliases"] == {"challenger": version}

    result = runner.invoke(
        app, ["registry", "promote", "--version", version, "--approver", "DINIZ12"]
    )
    assert result.exit_code == 1
    assert json.loads(result.stdout)["status"] == "error"
    assert "2023-11" in json.loads(result.stdout)["error"]
    assert registry_overview(NAME)["aliases"] == {"challenger": version}


def test_promote_twice_repairs_and_reports_already_champion(
    add_version: Callable[..., str], fake_publisher: Any
) -> None:
    version = add_version(val_mae=2.5)
    first = runner.invoke(
        app, ["registry", "promote", "--version", version, "--approver", "DINIZ12", "--pr", "7"]
    )
    assert first.exit_code == 0, first.output
    assert json.loads(first.stdout)["status"] == "promoted"
    promoted_at = tags(version)["promoted_at"]
    MlflowClient().delete_model_version_tag(NAME, version, "reference_mae")
    MlflowClient().delete_model_version_tag(NAME, version, "promotion_pr")

    again = runner.invoke(
        app, ["registry", "promote", "--version", version, "--approver", "someone-else"]
    )
    assert again.exit_code == 0, again.output
    data = json.loads(again.stdout)
    assert data["status"] == "already_champion"
    assert data["approver"] == "DINIZ12"  # the record of the first promotion is kept
    assert data["previous_champion_version"] is None
    assert fake_publisher.calls == [version, version]  # reference data checked again
    repaired = tags(version)
    assert repaired["reference_mae"] == "2.5"
    assert repaired["approver"] == "DINIZ12"
    assert repaired["promoted_at"] == promoted_at
    assert "promotion_pr" not in repaired  # not given this time, nothing invented
    assert registry_overview(NAME)["aliases"] == {"champion": version}


def test_promote_refuses_missing_and_non_candidate_versions(
    add_version: Callable[..., str], fake_publisher: Any
) -> None:
    version = add_version()
    with pytest.raises(PromotionRefusedError, match="no version 99"):
        promote_version(NAME, 99, approver="x", publish=fake_publisher)
    MlflowClient().delete_registered_model_alias(NAME, "challenger")
    with pytest.raises(PromotionRefusedError, match="neither @challenger nor @champion"):
        promote_version(NAME, version, approver="x", publish=fake_publisher)
    result = runner.invoke(app, ["registry", "promote", "--version", "99", "--approver", "x"])
    assert result.exit_code == 1
    assert fake_publisher.calls == []
    assert registry_overview(NAME)["aliases"] == {}


def test_mark_reverted_keeps_aliases(add_version: Callable[..., str]) -> None:
    version = add_version()
    written = mark_reverted(NAME, version, revert_pr=12, now=NOW)
    assert written == {
        "release_result": "reverted",
        "revert_pr": "12",
        "reverted_at": "2026-12-08T10:30:00+00:00",
    }
    assert {k: tags(version)[k] for k in written} == written
    assert registry_overview(NAME)["aliases"] == {"challenger": version}


def add_harness_fault(tiny_model: Any, *, alias: bool = True) -> str:
    """A faulty copy as the harness registers it (D28): no training, gate or MAE tags."""
    import mlflow

    from mlops_framework.training.tracking import log_duration_model, register

    predictor, frame = tiny_model
    mlflow.set_experiment(f"{NAME}-harness-faults")
    with mlflow.start_run(tags={"role": "harness-fault"}):
        logged = log_duration_model(predictor, frame)
    tags = {"harness_fault": "constant_output", "fault_source_version": "1"}
    tags["registered_by"] = "harness"
    mv = register(logged.model_uri, NAME, tags, alias="challenger" if alias else None)
    return str(mv.version)


def test_harness_fault_version_facts_and_body(registry_uri: str, tiny_model: Any) -> None:
    from mlops_framework.common.config import Settings
    from mlops_framework.promotion.service import promotion_body, version_facts

    version = add_harness_fault(tiny_model)
    facts = version_facts(NAME, int(version), "challenger")
    assert facts.harness_fault == "constant_output"
    assert facts.validation_month is None
    assert facts.challenger_mae is None
    assert facts.gate_verdict is None
    body = promotion_body(facts, 1, Settings().promotion, NAME)
    assert "| Validation month | not recorded |" in body
    assert "| Gate verdict | not recorded |" in body
    assert "harness fault: constant_output" in body


def test_promote_refuses_version_without_reference_mae_source(
    registry_uri: str, tiny_model: Any, fake_publisher: Any
) -> None:
    version = add_harness_fault(tiny_model)
    before = tags(version)
    with pytest.raises(ValueError, match="reference_mae cannot be written; refused"):
        promote_version(NAME, version, approver="DINIZ12", pr=5, publish=fake_publisher)
    result = runner.invoke(
        app, ["registry", "promote", "--version", version, "--approver", "DINIZ12"]
    )
    assert result.exit_code == 1
    assert "reference_mae cannot be written" in json.loads(result.stdout)["error"]
    assert fake_publisher.calls == []  # refused before the reference data
    assert tags(version) == before
    assert "reference_mae" not in tags(version)
    assert registry_overview(NAME)["aliases"] == {"challenger": version}


class MergedPromotion:
    """Stands in for the GitHub side of ``finalize``: pull request 7 is merged and names N."""

    def __init__(self, version: str) -> None:
        self.version = int(version)

    def merged_promotion(self, number: int, version: int) -> Any:
        from types import SimpleNamespace

        assert (number, version) == (7, self.version)
        return SimpleNamespace(merged_by="DINIZ12", merge_commit_sha="abc123")


def test_finalize_promotes_version_after_challenger_moved(
    add_version: Callable[..., str], fake_publisher: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M3-01: v2's promotion pull request is merged, then v3 takes @challenger."""
    from mlops_framework.promotion import cli as promotion_cli

    first = add_version(val_mae=4.0, month="2023-12")
    promote_version(NAME, first, approver="bootstrap", publish=fake_publisher)
    second = add_version(val_mae=3.0, month="2024-01")
    third = add_version(val_mae=2.9, month="2024-02")  # register moves @challenger to v3
    monkeypatch.setattr(promotion_cli, "promoter", lambda settings=None: MergedPromotion(second))
    result = runner.invoke(app, ["promotion", "finalize", "--version", second, "--pr", "7"])
    assert result.exit_code == 0, result.output
    doc = json.loads(result.stdout)
    assert doc["status"] == "promoted"
    assert doc["reference_key"] == f"{NAME}/v{second}/reference.parquet"
    assert registry_overview(NAME)["aliases"] == {"champion": second, "challenger": third}
    written = tags(second)
    assert written["approver"] == "DINIZ12"
    assert written["promotion_pr"] == "7"
    assert written["release_result"] == "promoted"
    assert written["previous_champion_version"] == first
    assert written["reference_mae"] == "3.0"
    assert fake_publisher.calls[-1] == second
    # by hand, the @challenger condition stays
    with pytest.raises(PromotionRefusedError, match="neither @challenger nor @champion"):
        promote_version(NAME, first, approver="x", publish=fake_publisher)


def test_finalize_refuses_reverted_version(
    add_version: Callable[..., str], fake_publisher: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mlops_framework.promotion import cli as promotion_cli

    version = add_version()
    mark_reverted(NAME, version, revert_pr=8)
    before = tags(version)
    monkeypatch.setattr(promotion_cli, "promoter", lambda settings=None: MergedPromotion(version))
    result = runner.invoke(app, ["promotion", "finalize", "--version", version, "--pr", "7"])
    assert result.exit_code == 1
    doc = json.loads(result.stdout)
    assert doc["status"] == "error"
    assert "release_result=reverted" in doc["error"]
    assert fake_publisher.calls == []
    assert tags(version) == before
    assert registry_overview(NAME)["aliases"] == {"challenger": version}
