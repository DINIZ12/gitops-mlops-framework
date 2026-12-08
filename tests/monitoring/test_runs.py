"""Commands end to end on a local store and a temporary MLflow store (offline, no energy)."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import lightgbm as lgb
import mlflow
import pandas as pd
import pytest
from typer.testing import CliRunner

from mlops_framework.cli import SUBCOMMANDS, app
from mlops_framework.common.config import Settings
from mlops_framework.common.storage import DataStore
from mlops_framework.features.columns import TARGET
from mlops_framework.model import CategoryState, DurationPredictor, FeatureSpec
from mlops_framework.monitoring import runs
from mlops_framework.registry.service import bootstrap_champion
from mlops_framework.training.baseline import ZonePairMedian
from mlops_framework.training.tracking import configure, log_duration_model, log_frame, register

MODEL = "nyc-green-duration"
runner = CliRunner()


def _json(output: str) -> dict[str, Any]:
    return json.loads(output)


@pytest.fixture
def champion(
    mlflow_env: dict[str, str],
    feature_table: pd.DataFrame,
    write_features: Callable[..., None],
) -> tuple[str, DataStore]:
    """Feature tables of 2024-01 and 2024-02; a version trained on 2024-01 as champion."""
    store = DataStore.local(mlflow_env["root"])
    write_features(store, "2024-01", feature_table)
    write_features(store, "2024-02", feature_table.head(600))
    spec = FeatureSpec.for_variant("a")
    state = CategoryState.fit(feature_table, spec.categorical)
    booster = lgb.train(
        {"objective": "l1", "verbosity": -1, "num_threads": 1, "seed": 1},
        lgb.Dataset(state.transform(feature_table, spec.inputs), feature_table[TARGET]),
        num_boost_round=5,
    )
    predictor = DurationPredictor(booster, state, spec)
    configure(mlflow_env["uri"], "training-tests")
    with mlflow.start_run():
        mlflow.log_metric("val_mae", 3.0)
        log_frame(ZonePairMedian.fit(feature_table).to_frame(), "b0", "b0_table.parquet")
        logged = log_duration_model(predictor, feature_table)
    tags = {"variant": "a", "validation_month": "2024-02", "train_window": "2024-01..2024-01"}
    version = str(register(logged.model_uri, MODEL, tags).version)
    bootstrap_champion(MODEL, version)
    return version, store


def test_monitoring_is_registered() -> None:
    assert "monitoring" in SUBCOMMANDS
    result = runner.invoke(app, ["monitoring", "--help"])
    assert result.exit_code == 0
    for command in ("publish-reference", "drift", "performance"):
        assert command in result.output


def test_publish_reference_drift_and_performance_commands(
    champion: tuple[str, DataStore],
    feature_table: pd.DataFrame,
    write_log: Callable[..., str],
    make_record: Callable[..., dict],
    to_requests: Callable,
    tmp_path: Path,
) -> None:
    version, store = champion
    result = runner.invoke(app, ["monitoring", "publish-reference", "--version", version])
    assert result.exit_code == 0, result.output
    published = _json(result.stdout)
    assert published["key"] == f"{MODEL}/v{version}/reference.parquet"
    assert published["months"] == ["2024-01"]
    assert published["rows"] == len(feature_table)
    assert set(published) >= {"model", "version", "months", "rows", "columns", "key"}

    # a window of 2024-01-01 .. 2024-01-07 with every reference row once
    day = date(2024, 1, 8)
    for i, inputs in enumerate(to_requests(feature_table)):
        write_log(
            store,
            day - timedelta(days=1 + i % 7),
            [make_record(inputs, request_id=f"r{i}")],
            seq=i,
        )
    out = tmp_path / "drift.json"
    result = runner.invoke(
        app, ["monitoring", "drift", "--date", day.isoformat(), "--no-energy", "--output", str(out)]
    )
    assert result.exit_code == 0, result.output
    drift = _json(result.stdout)
    assert drift == _json(out.read_text(encoding="utf-8"))
    assert drift["status"] == "ok"
    assert drift["champion_version"] == version
    assert drift["window"]["rows"] == len(feature_table)
    assert drift["significant_drift"] is False
    assert drift["pushgateway"]["pushed"] is False
    assert drift["cost"]["cpu_time_s"] is not None
    assert drift["cost"]["energy_error"] == "energy tracking disabled"
    assert store.read_json("monitoring", "drift/dt=2024-01-08/report.json") == drift
    run = mlflow.get_run(drift["tracking"]["run_id"])
    assert run.data.tags["monitoring"] == "drift"
    assert run.data.tags["status"] == "ok"
    assert run.data.metrics["window_rows"] == len(feature_table)
    assert "drift_score_trip_distance" in run.data.metrics
    assert "cost_cpu_time_s" in run.data.metrics
    experiment = mlflow.get_experiment(run.info.experiment_id)
    assert experiment.name == "nyc-green-duration-monitoring"

    result = runner.invoke(app, ["monitoring", "performance", "--month", "2024-02", "--no-energy"])
    assert result.exit_code == 0, result.output
    perf = _json(result.stdout)
    assert perf["status"] == "no_predictions"
    assert perf["reference_mae"] == 3.0
    assert perf["reference_validation_month"] == "2024-02"
    assert perf["rows"] == 600
    assert perf["champion_mae"] > 0
    assert perf["ratio"] == pytest.approx(perf["champion_mae"] / 3.0)
    assert perf["performance_condition"] is (perf["champion_mae"] > 3.3)
    perf_run = mlflow.get_run(perf["tracking"]["run_id"])
    assert perf_run.data.metrics["champion_mae"] == perf["champion_mae"]
    assert perf_run.data.tags["monitoring"] == "performance"


def test_bad_arguments() -> None:
    result = runner.invoke(app, ["monitoring", "drift", "--date", "2024-2-1"])
    assert result.exit_code != 0
    result = runner.invoke(app, ["monitoring", "performance", "--month", "2024-13"])
    assert result.exit_code != 0


def test_performance_for_month_reuses_the_stored_report(
    champion: tuple[str, DataStore], mlflow_env: dict[str, str]
) -> None:
    version, store = champion
    settings = Settings()
    calls: list[str] = []

    def evaluate(v: str, month: Any) -> dict[str, Any]:
        calls.append(v)
        return {"mae": 4.0, "rows": 10}

    pushed: list[str] = []
    first = runs.performance_for_month(
        "2024-02",
        settings=settings,
        store=store,
        energy=False,
        evaluate=evaluate,
        push_fn=lambda url, job, registry: pushed.append(job),
    )
    assert first["reused"] is False
    assert first["performance_condition"] is True
    second = runs.performance_for_month(
        "2024-02", settings=settings, store=store, energy=False, evaluate=evaluate
    )
    assert second["reused"] is True
    assert second["tracking"] == first["tracking"]
    assert calls == [version]
    assert pushed == []  # no Pushgateway URL configured


def test_runs_without_champion(mlflow_env: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLOPS_PUSHGATEWAY_URL", "http://pushgateway.invalid:9091")
    pushed: list[str] = []
    report = runs.run_drift(
        "2024-02-08",
        energy=False,
        push_fn=lambda url, job, registry: pushed.append(f"{url} {job}"),
    )
    assert report["status"] == "no_champion"
    assert report["pushgateway"]["pushed"] is True
    assert pushed == ["http://pushgateway.invalid:9091 mlops_monitoring_drift"]
    perf = runs.run_performance("2024-02", energy=False, push_fn=lambda *a, **k: None)
    assert perf["status"] == "no_champion"
    assert configure(mlflow_env["uri"], "x")
