"""The staged training path (``mlops training split`` ... ``register``) on synthetic data.

The staged path and the one-command run (``train_batch``) each train the same sequence of
batches in their own fresh MLflow store; every number, the gate report, the lineage and
the model hashes must be equal. The remaining tests cover the order of the stages, the run
status, retries, the cost per stage and the command line.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import pytest
from mlflow import MlflowClient
from typer.testing import CliRunner

from mlops_framework.cli import app
from mlops_framework.common.config import Settings, TrainingConfig
from mlops_framework.common.lineage import model_text_sha256
from mlops_framework.common.storage import DataStore
from mlops_framework.registry.service import bootstrap_champion
from mlops_framework.training import stages
from mlops_framework.training.cost import CostReport, combine_reports
from mlops_framework.training.data import load_months, plan_batch
from mlops_framework.training.gate import behaviour_tests
from mlops_framework.training.pipeline import fit_and_evaluate, train_batch
from mlops_framework.training.stages import StageEnv, StageError
from mlops_framework.training.tracking import register

NAME = "nyc-green-duration"
BATCH = "2024-04"
#: Summary fields that differ between two runs of the same computation.
VOLATILE = {"run_id", "variant_b_run_id", "model_uri", "variant_b_model_uri", "cost"}
#: Run artefacts and metrics of the M2 one-command run (names must not change).
M2_ARTEFACTS = {
    "plan.json",
    "config/training.json",
    "cost/cost_report.json",
    "b0/b0_table.parquet",
    "b0/b0_summary.json",
    "evaluation/validation_coverage.json",
    "evaluation/metrics_a.json",
    "evaluation/behaviour_a.json",
    "search/search_a.csv",
    "model_state/category_state_a.json",
    "model_state/category_state_a_inner.json",
    "gate/gate_report.json",
}
M2_METRICS = {
    "val_mae",
    "val_rmse",
    "inner_val_mae",
    "behaviour_share_within_range",
    "behaviour_min_prediction",
    "behaviour_min_decile_step",
    "behaviour_passed",
    "b0_val_mae",
    "b0_val_rmse",
    "variant_b_val_mae",
    "variant_b_val_rmse",
    "gate_passed",
    "b0_pair_coverage_validation",
    "rows_2024_01",
    "rows_2024_04",
    "cost_wall_time_s",
    "cost_cpu_time_s",
    "cost_peak_rss_mb",
}

runner = CliRunner()


def _env(settings: Settings, config: TrainingConfig, store: DataStore, uri: str) -> StageEnv:
    return StageEnv.build(settings=settings, config=config, store=store, tracking_uri=uri)


def _staged(env: StageEnv, batch: str = BATCH, *, fit_first: bool = False) -> dict[str, Any]:
    """The staged path, stage by stage (as the DAG runs it)."""
    run_id = stages.run_split(batch, env=env, energy=False)["run_id"]
    order = [stages.run_baseline, stages.run_fit]
    for stage in reversed(order) if fit_first else order:
        stage(run_id, env=env)
    stages.run_evaluate_challenger(run_id, env=env)
    stages.run_gate(run_id, env=env)
    return stages.run_register(run_id, env=env)


def _one_command(env: StageEnv, batch: str = BATCH) -> dict[str, Any]:
    summary = train_batch(
        batch,
        settings=env.settings,
        config=env.config,
        store=env.store,
        tracking_uri=env.tracking_uri,
        energy=False,
    )
    return summary.to_dict()


def _no_timing(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Search-table rows without ``fit_seconds`` (a timing)."""
    return [{k: v for k, v in row.items() if k != "fit_seconds"} for row in rows]


def _comparable(summary: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in summary.items() if k not in VOLATILE}
    out["search"] = {v: _no_timing(rows) for v, rows in summary["search"].items()}
    return out


def _artefacts(client: MlflowClient, run_id: str, path: str | None = None) -> set[str]:
    out: set[str] = set()
    for item in client.list_artifacts(run_id, path):
        if item.is_dir:
            out |= _artefacts(client, run_id, item.path)
        else:
            out.add(item.path)
    return out


def _content(uri: str, run_id: str) -> dict[str, Any]:
    """MLflow content of a run that must not depend on the path (no costs, no run ids)."""
    client = MlflowClient(uri)
    run = client.get_run(run_id)
    return {
        "name": run.info.run_name,
        "status": run.info.status,
        "metrics": {k: v for k, v in run.data.metrics.items() if not k.startswith("cost_")},
        "params": dict(run.data.params),
        "tags": {k: v for k, v in run.data.tags.items() if not k.startswith("mlflow.")},
        "artefacts": _artefacts(client, run_id),
    }


@dataclass
class PathRuns:
    """Results of the same sequence of batches through one path, in its own store."""

    uri: str
    initial: dict[str, Any]  # no champion: gate passes, version 1
    rejected: dict[str, Any]  # champion version 1, one-tree challenger: rejected
    promoted: dict[str, Any]  # weak champion, normal challenger: passes


def _sequence(
    path: Callable[[StageEnv], dict[str, Any]],
    settings: Settings,
    small: TrainingConfig,
    worse: TrainingConfig,
    store: DataStore,
    uri: str,
) -> PathRuns:
    initial = path(_env(settings, small, store, uri))
    mlflow.set_tracking_uri(uri)
    bootstrap_champion(NAME, "1")
    rejected = path(_env(settings, worse, store, uri))
    mlflow.set_tracking_uri(uri)
    weak = register(rejected["model_uri"], NAME, {**rejected["lineage"], "purpose": "weak"})
    bootstrap_champion(NAME, str(weak.version), force=True)
    promoted = path(_env(settings, small, store, uri))
    return PathRuns(uri, initial, rejected, promoted)


@pytest.fixture(scope="module")
def both_paths(
    settings: Settings,
    small_config: TrainingConfig,
    worse_config: TrainingConfig,
    synthetic_store: DataStore,
    mlflow_template_db: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, PathRuns]:
    out = {}
    previous = mlflow.get_tracking_uri()
    for label, path in (("one-command", _one_command), ("staged", _staged)):
        directory = tmp_path_factory.mktemp(f"mlflow-{label}")
        db = directory / "mlflow.db"
        db.write_bytes(mlflow_template_db.read_bytes())
        uri = f"sqlite:///{db.as_posix()}"
        with pytest.MonkeyPatch.context() as mp:
            mp.chdir(directory)
            out[label] = _sequence(path, settings, small_config, worse_config, synthetic_store, uri)
    mlflow.set_tracking_uri(previous)
    return out


@pytest.mark.parametrize("case", ["initial", "rejected", "promoted"])
def test_staged_path_equals_one_command_run(both_paths: dict[str, PathRuns], case: str) -> None:
    one, staged = both_paths["one-command"], both_paths["staged"]
    a, b = getattr(one, case), getattr(staged, case)
    assert _comparable(a) == _comparable(b)
    # spelled out: what requirement 4 names
    assert a["metrics"] == b["metrics"]
    assert a["gate"] == b["gate"]
    assert a["n_trees"] == b["n_trees"]
    assert a["theta"] == b["theta"]
    assert a["rows"] == b["rows"]
    assert a["lineage"] == b["lineage"]
    assert a["booster_sha256"] == b["booster_sha256"]
    assert a["registered_version"] == b["registered_version"]
    expected = {"initial": ("pass", None), "rejected": ("reject", "1"), "promoted": ("pass", "2")}
    verdict, champion = expected[case]
    assert b["gate"]["verdict"] == verdict
    assert b["champion_version"] == champion
    assert b["registered_version"] == {"initial": "1", "rejected": None, "promoted": "3"}[case]

    content_a, content_b = _content(one.uri, a["run_id"]), _content(staged.uri, b["run_id"])
    assert content_a == content_b
    assert content_b["status"] == "FINISHED"
    assert content_b["artefacts"] >= M2_ARTEFACTS
    assert set(MlflowClient(staged.uri).get_run(b["run_id"]).data.metrics) >= M2_METRICS
    child_a = _content(one.uri, a["variant_b_run_id"])
    child_b = _content(staged.uri, b["variant_b_run_id"])
    assert child_a == child_b
    assert child_b["tags"]["role"] == "comparison"
    if case == "rejected":
        assert "(i) FAILED" in content_b["tags"]["rejection_reasons"]
        assert "evaluation/champion_metrics.json" in content_b["artefacts"]
    if b["registered_version"]:
        mv = MlflowClient(staged.uri).get_model_version(NAME, b["registered_version"])
        mv_one = MlflowClient(one.uri).get_model_version(NAME, a["registered_version"])
        drop = {"run_id", "champion_set_at", "promoted_at"}  # run id and two timestamps
        assert {k: v for k, v in mv.tags.items() if k not in drop} == {
            k: v for k, v in mv_one.tags.items() if k not in drop
        }
        assert mv.tags["run_id"] == b["run_id"]
    if case == "promoted":  # the last run of the sequence holds @challenger
        alias = MlflowClient(staged.uri).get_model_version_by_alias(NAME, "challenger")
        assert str(alias.version) == b["registered_version"]


def test_staged_path_equals_the_in_memory_computation(
    both_paths: dict[str, PathRuns],
    small_config: TrainingConfig,
    synthetic_store: DataStore,
) -> None:
    """The stages reload models from MLflow; the numbers are those of fit_and_evaluate."""
    plan = plan_batch(BATCH, small_config)
    frames = load_months(synthetic_store, plan.months_used)
    result = fit_and_evaluate(plan, frames, small_config, seed=small_config.seed)
    staged = both_paths["staged"].initial
    assert staged["metrics"]["challenger"] == result.challenger.metrics.to_dict()
    assert staged["metrics"]["variant_b"] == result.variants["b"].metrics.to_dict()
    assert staged["metrics"]["b0"] == result.b0_metrics.to_dict()
    assert staged["gate"] == result.gate.to_dict()
    assert staged["rows"] == result.rows
    assert staged["metrics"]["unseen_categories_validation"] == result.unseen_validation
    assert staged["metrics"]["b0_pair_coverage_validation"] == result.b0_coverage
    for v, r in result.variants.items():
        assert staged["n_trees"][v] == r.n_trees
        assert staged["theta"][v] == r.theta
        assert staged["metrics"]["behaviour"][v] == r.behaviour.to_dict()
        table = r.search.table().to_dict(orient="records")
        assert _no_timing(staged["search"][v]) == _no_timing(table)
        assert staged["booster_sha256"][v] == model_text_sha256(
            r.predictor.booster.model_to_string()
        )


# --------------------------------------------------------------------------- order, status
@pytest.fixture
def env(
    settings: Settings,
    small_config: TrainingConfig,
    synthetic_store: DataStore,
    private_tracking_uri: str,
) -> StageEnv:
    return _env(settings, small_config, synthetic_store, private_tracking_uri)


def _status(env: StageEnv, run_id: str) -> str:
    return str(MlflowClient(env.tracking_uri).get_run(run_id).info.status)


def _tags(env: StageEnv, run_id: str) -> dict[str, str]:
    return dict(MlflowClient(env.tracking_uri).get_run(run_id).data.tags)


def test_baseline_and_fit_in_either_order_give_the_same_result(env: StageEnv) -> None:
    first = _staged(env)
    second = _staged(env, fit_first=True)
    assert first["run_id"] != second["run_id"]
    assert (first["registered_version"], second["registered_version"]) == ("1", "2")
    assert {**_comparable(first), "registered_version": None} == {
        **_comparable(second),
        "registered_version": None,
    }


def test_run_status_after_each_stage(env: StageEnv) -> None:
    split = stages.run_split(BATCH, env=env, energy=False)
    run_id = split["run_id"]
    assert {"batch", "seed", "run_id", "months", "champion_version"} <= set(split)
    assert split["months"] == ["2024-01", "2024-02", "2024-03", "2024-04"]
    assert split["champion_version"] is None
    assert _status(env, run_id) == "RUNNING"
    states = [("baseline", stages.run_baseline), ("fit", stages.run_fit)]
    states += [("evaluate-challenger", stages.run_evaluate_challenger)]
    states += [("gate", stages.run_gate)]
    for name, stage in states:
        stage(run_id, env=env)
        assert _status(env, run_id) == "RUNNING", name
        assert _tags(env, run_id)[f"stage.{name}"] == "completed"
    child = stages.read_record(run_id, "fit")["variant_b_run_id"]
    assert _status(env, child) == "RUNNING"
    summary = stages.run_register(run_id, env=env)
    assert _status(env, run_id) == "FINISHED"
    assert _status(env, child) == "FINISHED"
    assert stages.stage_states(_tags(env, run_id)) == dict.fromkeys(stages.STAGES, "completed")
    assert summary["registered_version"] == "1"


def test_completed_stages_are_safe_to_run_again(env: StageEnv) -> None:
    summary = _staged(env)
    run_id = summary["run_id"]
    client = MlflowClient(env.tracking_uri)

    def snapshot() -> tuple[Any, ...]:
        run = client.get_run(run_id)
        history = {k: len(client.get_metric_history(run_id, k)) for k in run.data.metrics}
        models = client.search_logged_models(experiment_ids=[run.info.experiment_id])
        return (
            run.info.status,
            dict(run.data.metrics),
            history,
            dict(run.data.tags),
            _artefacts(client, run_id),
            sorted(m.model_id for m in models),
            [str(v.version) for v in client.search_model_versions(f"name = '{NAME}'")],
        )

    before = snapshot()
    records = {}
    for name, stage in (
        ("baseline", stages.run_baseline),
        ("fit", stages.run_fit),
        ("evaluate-challenger", stages.run_evaluate_challenger),
        ("gate", stages.run_gate),
    ):
        records[name] = stage(run_id, env=env)
        assert records[name] == stages.read_record(run_id, name)
    again = stages.run_register(run_id, env=env)
    assert again == summary
    assert snapshot() == before


def test_wrong_order_fails_with_a_clear_message(env: StageEnv) -> None:
    run_id = stages.run_split(BATCH, env=env, energy=False)["run_id"]
    with pytest.raises(StageError, match="stage gate needs evaluate-challenger"):
        stages.run_gate(run_id, env=env)
    with pytest.raises(StageError, match="stage evaluate-challenger needs baseline, fit"):
        stages.run_evaluate_challenger(run_id, env=env)
    stages.run_baseline(run_id, env=env)
    with pytest.raises(StageError, match="needs fit to have completed"):
        stages.run_evaluate_challenger(run_id, env=env)
    with pytest.raises(StageError, match="stage register needs gate"):
        stages.run_register(run_id, env=env)
    # refusals change nothing: the stages that did not start are still pending
    states = stages.stage_states(_tags(env, run_id))
    assert states["evaluate-challenger"] == states["gate"] == states["register"] == "pending"
    assert _status(env, run_id) == "RUNNING"


def test_unknown_run_and_foreign_run_fail_cleanly(env: StageEnv) -> None:
    with pytest.raises(StageError, match="unknown run id"):
        stages.run_baseline("0123456789abcdef0123456789abcdef", env=env)
    with pytest.raises(StageError, match="unknown run id"):
        stages.run_fit("not-a-run", env=env)
    other = MlflowClient(env.tracking_uri).create_run("0")  # not a training run
    with pytest.raises(StageError, match="not created by a completed `mlops training split`"):
        stages.run_baseline(other.info.run_id, env=env)


def test_changed_configuration_is_refused(env: StageEnv, worse_config: TrainingConfig) -> None:
    run_id = stages.run_split(BATCH, env=env, energy=False)["run_id"]
    other = StageEnv.build(
        settings=env.settings, config=worse_config, store=env.store, tracking_uri=env.tracking_uri
    )
    with pytest.raises(StageError, match="training configuration differs"):
        stages.run_baseline(run_id, env=other)


def test_changed_data_after_split_is_refused(
    env: StageEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = stages.run_split(BATCH, env=env, energy=False)["run_id"]
    real = stages.verify_data_chain

    def republished(store: DataStore, months: Any) -> dict[str, Any]:
        hashes = real(store, months)
        return {m: {**h, "sha256": "0" * 64} if m == "2024-02" else h for m, h in hashes.items()}

    monkeypatch.setattr(stages, "verify_data_chain", republished)
    with pytest.raises(StageError, match="the data of 2024-02 changed after split"):
        stages.run_baseline(run_id, env=env)
    assert _tags(env, run_id)["stage.baseline"] == "failed"


def test_failed_stage_stays_running_and_a_retry_completes_it(
    env: StageEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    reference = _staged(env)
    run_id = stages.run_split(BATCH, env=env, energy=False)["run_id"]
    stages.run_baseline(run_id, env=env)
    real = stages.fit_variant

    def fail_on_b(*args: Any, **kwargs: Any) -> Any:
        if args[-1] == "b":
            raise RuntimeError("pod evicted")
        return real(*args, **kwargs)

    monkeypatch.setattr(stages, "fit_variant", fail_on_b)
    with pytest.raises(RuntimeError, match="pod evicted"):
        stages.run_fit(run_id, env=env)
    tags = _tags(env, run_id)
    assert tags["stage.fit"] == "failed"
    assert tags["stage.fit.error"] == "RuntimeError: pod evicted"
    assert _status(env, run_id) == "RUNNING"
    client = MlflowClient(env.tracking_uri)
    experiment = client.get_run(run_id).info.experiment_id
    child = stages._child_run_id(client, experiment, run_id)
    assert child is not None
    assert _status(env, child) == "RUNNING"

    monkeypatch.setattr(stages, "fit_variant", real)
    stages.run_fit(run_id, env=env)
    tags = _tags(env, run_id)
    assert tags["stage.fit"] == "completed"
    assert "stage.fit.error" not in tags
    assert stages.read_record(run_id, "fit")["variant_b_run_id"] == child  # child reused
    for rid in (run_id, child):  # the model of the failed attempt is gone
        models = client.search_logged_models(
            experiment_ids=[experiment], filter_string=f"source_run_id = '{rid}'"
        )
        assert len(models) == 1
    stages.run_evaluate_challenger(run_id, env=env)
    stages.run_gate(run_id, env=env)
    summary = stages.run_register(run_id, env=env)
    assert _comparable(summary) == {**_comparable(reference), "registered_version": "2"}
    assert len(client.get_run(run_id).inputs.dataset_inputs) == 4


def test_one_command_run_is_marked_failed_when_a_stage_fails(
    env: StageEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("gate broke")

    monkeypatch.setattr(stages, "apply_gate", broken)
    with pytest.raises(RuntimeError, match="gate broke"):
        _one_command(env)
    client = MlflowClient(env.tracking_uri)
    (run,) = client.search_runs(
        [client.get_experiment_by_name("nyc-green-duration").experiment_id],
        filter_string="tags.role = 'challenger'",
    )
    assert run.info.status == "FAILED"
    assert run.data.tags["stage.gate"] == "failed"
    child = stages._child_run_id(client, run.info.experiment_id, run.info.run_id)
    assert child is not None
    assert _status(env, child) == "FAILED"


# --------------------------------------------------------------------------- cost
def test_cost_per_stage_and_totals(both_paths: dict[str, PathRuns]) -> None:
    staged, one = both_paths["staged"], both_paths["one-command"]
    summary = staged.initial
    metrics = MlflowClient(staged.uri).get_run(summary["run_id"]).data.metrics
    per_stage = {}
    for stage in stages.STAGES:
        prefix = stages.cost_prefix(stage)
        assert f"{prefix}wall_time_s" in metrics, stage
        assert f"{prefix}cpu_time_s" in metrics, stage
        assert f"{prefix}peak_rss_mb" in metrics, stage
        per_stage[stage] = summary["cost"]["stages"][stage]
    assert metrics["cost_cpu_time_s"] == pytest.approx(
        sum(metrics[f"{stages.cost_prefix(s)}cpu_time_s"] for s in stages.STAGES)
    )
    assert metrics["cost_wall_time_s"] == pytest.approx(
        sum(metrics[f"{stages.cost_prefix(s)}wall_time_s"] for s in stages.STAGES)
    )
    assert metrics["cost_peak_rss_mb"] == max(
        metrics[f"{stages.cost_prefix(s)}peak_rss_mb"] for s in stages.STAGES
    )
    assert summary["cost"]["energy_error"] == "energy tracking disabled"  # --no-energy at split
    assert summary["cost"]["energy_kwh"] is None
    assert summary["cost"]["unmeasured_stages"] == []
    # the one-command run keeps its single measurement
    one_metrics = MlflowClient(one.uri).get_run(one.initial["run_id"]).data.metrics
    assert not any(k.startswith(stages.cost_prefix("split")) for k in one_metrics)
    assert "cost_cpu_time_s" in one_metrics
    assert "stages" not in one.initial["cost"]
    assert one.initial["cost"]["energy_error"] == "energy tracking disabled"


def test_combine_reports() -> None:
    a = CostReport(wall_time_s=2.0, cpu_time_s=3.0, peak_rss_mb=100.0, energy_kwh=0.1,
                   emissions_kg_co2eq=0.01, country_iso_code="TUR")  # fmt: skip
    b = CostReport(wall_time_s=4.0, cpu_time_s=1.0, peak_rss_mb=300.0, energy_kwh=0.2,
                   emissions_kg_co2eq=0.02, country_iso_code="TUR")  # fmt: skip
    total = combine_reports({"x": a, "y": b})
    assert (total.wall_time_s, total.cpu_time_s, total.peak_rss_mb) == (6.0, 4.0, 300.0)
    assert total.cpu_utilisation == pytest.approx(4.0 / 6.0)
    assert total.energy_kwh == pytest.approx(0.3)
    assert total.energy_error is None
    assert total.country_iso_code == "TUR"
    no_energy = CostReport(wall_time_s=1.0, cpu_time_s=1.0, energy_error="CodeCarbon failed")
    mixed = combine_reports({"x": a, "z": no_energy})
    assert mixed.energy_kwh is None
    assert mixed.energy_error == "z: CodeCarbon failed"


def test_behaviour_round_trip(training_config: TrainingConfig) -> None:
    import numpy as np

    rng = np.random.default_rng(1)
    dist = rng.uniform(0.1, 20, 500)
    pred = 2 + 3 * dist + rng.normal(0, 0.5, 500)
    result = behaviour_tests(pred, dist, training_config.gate.behaviour)
    data = json.loads(json.dumps(result.to_dict()))
    assert stages.behaviour_from_dict(data) == result


# --------------------------------------------------------------------------- command line
def test_stage_commands(cli_env: Path) -> None:
    split = runner.invoke(app, ["training", "split", "--batch", BATCH, "--no-energy"])
    assert split.exit_code == 0, split.output
    plan = json.loads(split.stdout)
    run_id = plan["run_id"]
    assert plan["batch"] == BATCH
    assert plan["champion_version"] is None
    for command in ("fit", "baseline", "evaluate-challenger"):
        result = runner.invoke(app, ["training", command, "--run-id", run_id])
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout)["stage"] == command
    gate = runner.invoke(app, ["training", "gate", "--run-id", run_id])
    assert gate.exit_code == 0, gate.output
    assert json.loads(gate.stdout)["verdict"] == "pass"
    registered = runner.invoke(app, ["training", "register", "--run-id", run_id])
    assert registered.exit_code == 0, registered.output
    summary = json.loads(registered.stdout)
    run = runner.invoke(app, ["training", "run", "--batch", BATCH, "--no-energy",
                              "--no-register"])  # fmt: skip
    assert run.exit_code == 0, run.output
    one = json.loads(run.stdout)
    assert list(summary) == list(one)
    assert summary["registered_version"] == "1"
    assert _comparable(summary) == {**_comparable(one), "registered_version": "1"}
    assert summary["cost"]["energy_error"] == "energy tracking disabled"


def test_stage_commands_refuse_cleanly(cli_env: Path) -> None:
    unknown = runner.invoke(app, ["training", "baseline", "--run-id", "f" * 32])
    assert unknown.exit_code == 1
    assert "error: unknown run id" in unknown.stderr
    assert "Traceback" not in unknown.output
    split = runner.invoke(app, ["training", "split", "--batch", BATCH, "--no-energy"])
    run_id = json.loads(split.stdout)["run_id"]
    early = runner.invoke(app, ["training", "gate", "--run-id", run_id])
    assert early.exit_code == 1
    assert "error: stage gate needs evaluate-challenger" in early.stderr
    assert early.stdout == ""
