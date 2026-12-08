"""``mlops monitoring plan``: what a monitoring run of a day has to do (reads only)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pandas as pd
from mlflow import MlflowClient
from typer.testing import CliRunner

from mlops_framework.cli import app
from mlops_framework.common.storage import DataStore
from mlops_framework.monitoring.plan import newest_feature_month, plan_day

MODEL = "nyc-green-duration"
runner = CliRunner()


def _performance(store: DataStore, month: str, version: str | None, status: str = "ok") -> None:
    store.write_json(
        {"month": month, "champion_version": version, "status": status},
        "monitoring",
        f"performance/{month}/report.json",
    )


def test_empty_store(tmp_store: DataStore) -> None:
    assert plan_day("2024-05-10", store=tmp_store, champion_version=None) == {
        "date": "2024-05-10",
        "champion_version": None,
        "newest_batch": None,
        "performance_month": None,
        "drift_report_exists": False,
    }


def test_newest_batch_and_performance_month(
    tmp_store: DataStore,
    feature_table: pd.DataFrame,
    write_features: Callable[[DataStore, str, pd.DataFrame], None],
) -> None:
    small = feature_table.head(50)
    for month in ("2024-02", "2024-03", "2023-12"):
        write_features(tmp_store, month, small)
    tmp_store.write_json({}, "features", "green/2024-09/features_meta.json")  # no table
    assert str(newest_feature_month(tmp_store)) == "2024-03"

    plan = plan_day("2024-04-02", store=tmp_store, champion_version="2")
    assert (plan["newest_batch"], plan["performance_month"]) == ("2024-03", "2024-03")
    _performance(tmp_store, "2024-03", "2")  # usable report for the champion: nothing to do
    done = plan_day("2024-04-02", store=tmp_store, champion_version="2")
    assert done["performance_month"] is None
    # a report for another version, or one without labels, is not reused
    assert plan_day("2024-04-02", store=tmp_store, champion_version="3")["performance_month"] == (
        "2024-03"
    )
    _performance(tmp_store, "2024-03", "2", status="no_labels")
    assert plan_day("2024-04-02", store=tmp_store, champion_version="2")["performance_month"] == (
        "2024-03"
    )
    # without a champion no report is usable
    assert plan_day("2024-04-02", store=tmp_store, champion_version=None)["performance_month"] == (
        "2024-03"
    )


def test_drift_report_exists(tmp_store: DataStore) -> None:
    tmp_store.write_json({}, "monitoring", "drift/dt=2024-05-10/report.json")
    assert plan_day("2024-05-10", store=tmp_store, champion_version=None)["drift_report_exists"]
    assert not plan_day("2024-05-11", store=tmp_store, champion_version=None)["drift_report_exists"]


def test_plan_command_reads_only(
    mlflow_env: dict[str, str],
    feature_table: pd.DataFrame,
    write_features: Callable[[DataStore, str, pd.DataFrame], None],
) -> None:
    store = DataStore.local(mlflow_env["root"])
    no_champion = runner.invoke(app, ["monitoring", "plan", "--date", "2024-05-10"])
    assert no_champion.exit_code == 0, no_champion.output
    assert json.loads(no_champion.stdout)["champion_version"] is None

    write_features(store, "2024-04", feature_table.head(50))
    client = MlflowClient(mlflow_env["uri"])
    client.create_registered_model(MODEL)
    mv = client.create_model_version(MODEL, source=str(Path(mlflow_env["root"]) / "m"))
    client.set_registered_model_alias(MODEL, "champion", str(mv.version))
    before = {e.name for e in client.search_experiments()}
    files_before = sorted(p for p in Path(mlflow_env["root"]).rglob("*") if p.is_file())
    result = runner.invoke(app, ["monitoring", "plan", "--date", "2024-05-10"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        "date": "2024-05-10",
        "champion_version": str(mv.version),
        "newest_batch": "2024-04",
        "performance_month": "2024-04",
        "drift_report_exists": False,
    }
    # no experiment, no run and no file was created
    assert {e.name for e in client.search_experiments()} == before
    assert sorted(p for p in Path(mlflow_env["root"]).rglob("*") if p.is_file()) == files_before
    bad = runner.invoke(app, ["monitoring", "plan", "--date", "2024-5-10"])
    assert bad.exit_code != 0
