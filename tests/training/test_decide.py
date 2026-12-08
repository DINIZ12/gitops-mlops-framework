"""``mlops training decide`` (retraining rule of Eq. 12) and ``mlops training abort``.

The decision only reads: stored drift and performance reports (written here by hand in the
layout of the monitoring component), the ``@champion`` alias and the training runs. Each test
gets a fresh MLflow store and a fresh local data store.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import mlflow
import pytest
from mlflow import MlflowClient
from typer.testing import CliRunner

from mlops_framework.cli import app
from mlops_framework.common.config import Settings, TrainingConfig
from mlops_framework.common.months import Month
from mlops_framework.common.storage import DataStore
from mlops_framework.training import decide, stages
from mlops_framework.training.stages import StageEnv, StageError

NAME = "nyc-green-duration"
TRAINING_EXPERIMENT = "nyc-green-duration"
MONITORING_EXPERIMENT = "nyc-green-duration-monitoring"
BATCH = "2024-04"
AS_OF = "2024-05-10"
NOW = datetime(2024, 5, 10, 6, 30, 15, tzinfo=UTC)
runner = CliRunner()


# --------------------------------------------------------------------------- fixtures
class World:
    """A fresh MLflow store, a local data store and helpers to set the facts."""

    def __init__(self, uri: str, root: Path, config_dir: Path) -> None:
        self.uri = uri
        self.root = root
        self.config_dir = config_dir
        self.store = DataStore.local(root)
        self.client = MlflowClient(uri)

    def settings(self) -> Settings:
        return Settings(self.config_dir)

    def champion(self, version_count: int = 1) -> str:
        """Register ``version_count`` versions; the last one becomes ``@champion``."""
        self.client.create_registered_model(NAME)  # once per test
        mv = None
        for _ in range(version_count):
            mv = self.client.create_model_version(NAME, source=str(self.root / "model"))
        assert mv is not None
        self.client.set_registered_model_alias(NAME, "champion", str(mv.version))
        return str(mv.version)

    def training_run(self, batch: str = BATCH, status: str = "FINISHED", **tags: str) -> str:
        experiment = self.client.get_experiment_by_name(TRAINING_EXPERIMENT)
        exp_id = (
            experiment.experiment_id
            if experiment
            else self.client.create_experiment(TRAINING_EXPERIMENT)
        )
        run = self.client.create_run(exp_id, tags={"role": "challenger", "batch": batch, **tags})
        if status != "RUNNING":
            self.client.set_terminated(run.info.run_id, status)
        return str(run.info.run_id)

    def drift(
        self,
        day: str,
        *,
        champion: str | None,
        significant: bool = True,
        status: str = "ok",
    ) -> str:
        key = f"drift/dt={day}/report.json"
        persistent = ["PULocationID"] if significant else []
        self.store.write_json(
            {
                "date": day,
                "status": status,
                "champion_version": champion,
                "significant_drift": significant,
                "persistent_features": persistent,
                "drifted_features": persistent,
            },
            "monitoring",
            key,
        )
        return key

    def performance(
        self,
        month: str = BATCH,
        *,
        champion: str | None,
        degraded: bool = True,
        status: str = "ok",
    ) -> str:
        key = f"performance/{month}/report.json"
        self.store.write_json(
            {
                "month": month,
                "status": status,
                "champion_version": champion,
                "champion_mae": 3.3 if degraded else 2.8,
                "reference_mae": 2.7,
                "ratio": (3.3 if degraded else 2.8) / 2.7,
                "margin": 0.1,
                "performance_condition": degraded,
            },
            "monitoring",
            key,
        )
        return key

    def decide(self, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("as_of", AS_OF)
        kwargs.setdefault("now", NOW)
        return decide.run_decision(BATCH, settings=self.settings(), store=self.store, **kwargs)


@pytest.fixture
def world(
    mlflow_template_db: Path,
    config_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[World]:
    db = tmp_path / "mlflow.db"
    db.write_bytes(mlflow_template_db.read_bytes())
    uri = f"sqlite:///{db.as_posix()}"
    root = tmp_path / "data"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLOPS_MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLOPS_STORAGE_KIND", "local")
    monkeypatch.setenv("MLOPS_STORAGE_ROOT", str(root))
    monkeypatch.setenv("MLOPS_CONFIG_DIR", str(config_dir))
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(uri)
    yield World(uri, root, config_dir)
    mlflow.set_tracking_uri(previous)


# --------------------------------------------------------------------------- the rule
@pytest.mark.parametrize("cooldown", [False, True], ids=["no-cooldown", "cooldown"])
@pytest.mark.parametrize(
    ("drift", "performance", "expected"),
    [
        (True, False, ["drift"]),
        (False, True, ["performance"]),
        (True, True, ["drift", "performance"]),
        (False, False, ["no_condition"]),
    ],
    ids=["drift-only", "performance-only", "both", "none"],
)
def test_truth_table(
    world: World, drift: bool, performance: bool, expected: list[str], cooldown: bool
) -> None:
    version = world.champion()
    world.drift("2024-05-09", champion=version, significant=drift)
    world.performance(champion=version, degraded=performance)
    run_id = world.training_run() if cooldown else None
    doc = world.decide()
    if cooldown:
        assert (doc["decision"], doc["reasons"]) == ("skip", ["cooldown"])
        assert doc["cooldown"] == {"met": True, "run_id": run_id}
    else:
        retrain = expected != ["no_condition"]
        assert doc["decision"] == ("retrain" if retrain else "skip")
        assert doc["reasons"] == expected
        assert doc["cooldown"] == {"met": False, "run_id": None}
    # the condition blocks are filled in every case
    assert doc["drift"]["met"] is drift
    assert doc["performance"]["met"] is performance
    assert doc["champion_version"] == version
    assert doc["batch"] == BATCH
    assert doc["as_of"] == AS_OF
    assert doc["trigger"] == "manual"


@pytest.mark.parametrize("cooldown", [False, True], ids=["no-cooldown", "cooldown"])
def test_no_champion(world: World, cooldown: bool) -> None:
    world.drift("2024-05-09", champion=None, significant=False, status="no_champion")
    run_id = world.training_run() if cooldown else None
    doc = world.decide()
    assert doc["champion_version"] is None
    if cooldown:  # the cool-down is checked first
        assert (doc["decision"], doc["reasons"]) == ("skip", ["cooldown"])
        assert doc["cooldown"]["run_id"] == run_id
    else:
        assert (doc["decision"], doc["reasons"]) == ("retrain", ["no_champion"])
    assert doc["drift"]["reason"] == "no_champion"
    assert doc["performance"]["reason"] == "missing"


def test_drift_reasons_for_not_counting(world: World) -> None:
    version = world.champion(version_count=2)
    assert world.decide()["drift"]["reason"] == "missing"
    world.drift("2024-05-09", champion="1")
    assert world.decide()["drift"]["reason"] == "other_champion"
    world.drift("2024-05-09", champion=version, significant=False)
    assert world.decide()["drift"]["reason"] == "not_significant"
    world.drift("2024-05-09", champion=version, status="insufficient_data")
    assert world.decide()["drift"]["reason"] == "insufficient_data"
    key = world.drift("2024-05-09", champion=version)
    block = world.decide()["drift"]
    assert block["met"] is True
    assert block["reason"] == "significant_drift"
    assert block["report_key"] == key
    assert block["report_date"] == "2024-05-09"
    assert block["persistent_features"] == ["PULocationID"]


def test_as_of_chooses_the_newest_report_not_after_it(world: World) -> None:
    version = world.champion()
    world.drift("2024-05-01", champion=version, significant=True)
    world.drift("2024-05-05", champion=version, significant=False)
    world.drift("2024-05-20", champion=version, significant=True)  # after as_of: ignored
    assert world.decide(as_of="2024-05-10")["drift"]["report_date"] == "2024-05-05"
    older = world.decide(as_of="2024-05-04")["drift"]
    assert (older["report_date"], older["met"]) == ("2024-05-01", True)
    assert world.decide(as_of="2024-04-30")["drift"]["reason"] == "missing"
    assert world.decide(as_of="2024-05-20")["drift"]["report_date"] == "2024-05-20"


def test_as_of_defaults_to_today_utc(world: World) -> None:
    world.champion()
    doc = decide.run_decision(BATCH, settings=world.settings(), store=world.store)
    assert doc["as_of"] == datetime.now(UTC).date().isoformat()


def test_performance_reasons_for_not_counting(world: World) -> None:
    version = world.champion(version_count=2)
    assert world.decide()["performance"]["reason"] == "missing"
    world.performance(champion="1")
    assert world.decide()["performance"]["reason"] == "other_champion"
    world.performance(champion=version, degraded=False)
    block = world.decide()["performance"]
    assert (block["met"], block["reason"]) == (False, "not_degraded")
    assert block["ratio"] == pytest.approx(2.8 / 2.7)
    for status in ("no_labels", "no_champion"):
        world.performance(champion=version, status=status)
        assert world.decide()["performance"]["reason"] == status
    # no_predictions: the offline condition was computed, so the report counts
    world.performance(champion=version, status="no_predictions")
    assert world.decide()["performance"]["met"] is True
    key = world.performance(champion=version)
    block = world.decide()["performance"]
    assert (block["met"], block["reason"], block["report_key"]) == (True, "degraded", key)
    assert (block["champion_mae"], block["reference_mae"]) == (3.3, 2.7)
    world.performance(month="2024-03", champion=version, degraded=True)  # another month
    world.store.delete("monitoring", key)
    assert world.decide()["performance"]["reason"] == "missing"


@pytest.mark.parametrize(
    ("status", "tags", "counts"),
    [
        ("RUNNING", {}, False),
        ("FAILED", {}, False),
        ("FINISHED", {"gate_verdict": "reject"}, True),
        ("FINISHED", {"role": "comparison"}, False),
    ],
    ids=["running", "failed", "rejected-finished", "child-run"],
)
def test_cooldown_counts_only_finished_challenger_runs(
    world: World, status: str, tags: dict[str, str], counts: bool
) -> None:
    world.champion()
    run_id = world.training_run(status=status, **tags)
    world.training_run(batch="2024-03")  # another batch never counts
    doc = world.decide()
    assert doc["cooldown"] == {"met": counts, "run_id": run_id if counts else None}


def test_decision_is_recorded_three_times(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLOPS_PUSHGATEWAY_URL", "http://pushgateway.test:9091")
    version = world.champion()
    world.drift("2024-05-09", champion=version)
    pushed: list[tuple[str, str, Any]] = []

    def push(url: str, *, job: str, registry: Any) -> None:
        pushed.append((url, job, registry))

    doc = world.decide(trigger="monitoring:drift", push_fn=push)
    # (1) the stored document
    key = "decisions/2024-04/20240510T063015Z.json"
    assert doc["record_key"] == key
    assert world.store.read_json("monitoring", key) == doc
    # (2) one MLflow run in the monitoring experiment, none in the training experiment
    monitoring = world.client.get_experiment_by_name(MONITORING_EXPERIMENT)
    (run,) = world.client.search_runs([monitoring.experiment_id])
    assert run.info.run_id == doc["tracking"]["run_id"]
    assert run.data.tags["role"] == "retraining_decision"
    assert run.data.tags["batch"] == BATCH
    assert run.data.tags["decision"] == "retrain"
    assert run.data.tags["trigger"] == "monitoring:drift"
    path = mlflow.artifacts.download_artifacts(
        run_id=run.info.run_id, artifact_path="decision/decision.json"
    )
    stored = json.loads(Path(path).read_text("utf-8"))
    assert {k: v for k, v in stored.items() if k != "pushgateway"} == {
        k: v for k, v in doc.items() if k != "pushgateway"
    }
    assert world.client.get_experiment_by_name(TRAINING_EXPERIMENT) is None
    # (3) the Pushgateway gauges
    ((url, job, registry),) = pushed
    assert (url, job) == ("http://pushgateway.test:9091", "mlops_training_decision")
    values = {
        (s.name, s.labels.get("batch")): s.value
        for metric in registry.collect()
        for s in metric.samples
    }
    assert values == {
        ("mlops_training_decision_last_timestamp_seconds", BATCH): NOW.timestamp(),
        ("mlops_training_decision_retrain", BATCH): 1.0,
        ("mlops_training_decision_drift", BATCH): 1.0,
        ("mlops_training_decision_performance", BATCH): 0.0,
        ("mlops_training_decision_cooldown", BATCH): 0.0,
        ("mlops_training_decision_no_champion", BATCH): 0.0,
    }
    assert doc["pushgateway"]["pushed"] is True
    assert doc["warnings"] == []
    # a second decision is a second record and a second run; the cool-down still sees none
    world.decide(now=datetime(2024, 5, 11, tzinfo=UTC))
    assert len(world.store.list_keys("monitoring", "decisions/2024-04")) == 2
    assert world.decide()["cooldown"]["met"] is False


def test_failed_push_is_a_warning(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLOPS_PUSHGATEWAY_URL", "http://pushgateway.test:9091")
    world.champion()

    def down(url: str, *, job: str, registry: Any) -> None:
        raise ConnectionError("gateway down")

    doc = world.decide(push_fn=down)
    assert doc["decision"] == "skip"
    assert doc["pushgateway"]["pushed"] is False
    assert doc["warnings"] == ["Pushgateway push failed: ConnectionError: gateway down"]
    assert world.store.exists("monitoring", doc["record_key"])


def test_decide_is_a_pure_function_of_the_facts() -> None:
    met = {"met": True}
    not_met = {"met": False}
    args = {"batch": Month.parse(BATCH), "as_of": date(2024, 5, 10), "trigger": "t"}
    doc = decide.decide(**args, champion_version="3", cooldown_run_id=None, drift=met,
                        performance=not_met)  # fmt: skip
    assert (doc["decision"], doc["reasons"]) == ("retrain", ["drift"])
    doc = decide.decide(**args, champion_version=None, cooldown_run_id="r", drift=met,
                        performance=met)  # fmt: skip
    assert (doc["decision"], doc["reasons"]) == ("skip", ["cooldown"])


def test_decide_command(world: World) -> None:
    version = world.champion()
    world.performance(champion=version)
    result = runner.invoke(
        app, ["training", "decide", "--batch", BATCH, "--as-of", AS_OF, "--trigger", "replay"]
    )
    assert result.exit_code == 0, result.output
    doc = json.loads(result.stdout)
    assert (doc["decision"], doc["reasons"], doc["trigger"]) == (
        "retrain",
        ["performance"],
        "replay",
    )
    world.training_run()
    skip = runner.invoke(app, ["training", "decide", "--batch", BATCH])
    assert skip.exit_code == 0, skip.output  # a skip is not an error
    assert json.loads(skip.stdout)["decision"] == "skip"
    bad = runner.invoke(app, ["training", "decide", "--batch", BATCH, "--as-of", "10.05.2024"])
    assert bad.exit_code != 0


# --------------------------------------------------------------------------- abort
@pytest.fixture
def stage_env(
    settings: Settings,
    small_config: TrainingConfig,
    synthetic_store: DataStore,
    private_tracking_uri: str,
) -> StageEnv:
    return StageEnv.build(
        settings=settings, config=small_config, store=synthetic_store,
        tracking_uri=private_tracking_uri,
    )  # fmt: skip


def _status(env: StageEnv, run_id: str) -> str:
    return str(MlflowClient(env.tracking_uri).get_run(run_id).info.status)


def test_abort_marks_parent_and_child_failed_and_is_harmless_twice(stage_env: StageEnv) -> None:
    run_id = stages.run_split(BATCH, env=stage_env, energy=False)["run_id"]
    stages.run_fit(run_id, env=stage_env)
    child = stages.read_record(run_id, "fit")["variant_b_run_id"]
    result = stages.abort_run(run_id, reason="DAG run failed", env=stage_env)
    assert result["status"] == "aborted"
    assert result["previous_status"] == "RUNNING"
    assert result["variant_b_run_id"] == child
    assert _status(stage_env, run_id) == _status(stage_env, child) == "FAILED"
    tags = MlflowClient(stage_env.tracking_uri).get_run(run_id).data.tags
    assert (tags["aborted"], tags["aborted_reason"]) == ("true", "DAG run failed")
    again = stages.abort_run(run_id, reason="DAG run failed", env=stage_env)
    assert (again["status"], again["previous_status"]) == ("aborted", "FAILED")
    assert _status(stage_env, run_id) == "FAILED"


def test_abort_leaves_a_finished_run_alone(stage_env: StageEnv) -> None:
    run_id = stages.run_split(BATCH, env=stage_env, energy=False)["run_id"]
    MlflowClient(stage_env.tracking_uri).set_terminated(run_id, "FINISHED")
    result = stages.abort_run(run_id, env=stage_env)
    assert result["status"] == "finished"
    assert _status(stage_env, run_id) == "FINISHED"
    assert "aborted" not in MlflowClient(stage_env.tracking_uri).get_run(run_id).data.tags


def test_abort_refuses_foreign_and_unknown_runs(stage_env: StageEnv) -> None:
    other = MlflowClient(stage_env.tracking_uri).create_run("0")
    with pytest.raises(StageError, match="not created by `mlops training split`"):
        stages.abort_run(other.info.run_id, env=stage_env)
    assert _status(stage_env, other.info.run_id) == "RUNNING"
    with pytest.raises(StageError, match="unknown run id"):
        stages.abort_run("f" * 32, env=stage_env)


def test_abort_command(cli_env: Path) -> None:
    split = runner.invoke(app, ["training", "split", "--batch", BATCH, "--no-energy"])
    run_id = json.loads(split.stdout)["run_id"]
    result = runner.invoke(app, ["training", "abort", "--run-id", run_id, "--reason", "test"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["status"] == "aborted"
    other = MlflowClient().create_run("0")
    refused = runner.invoke(app, ["training", "abort", "--run-id", other.info.run_id])
    assert refused.exit_code == 1
    assert "error: run" in refused.stderr
