"""End-to-end training on synthetic data against a temporary local MLflow store.

The module shares one MLflow store. The prerequisites of a test (initial challenger, champion
bootstrap, forced worse challenger) are module-scoped fixtures that run on first use, so every
test also runs alone and in any order. Facts that later tests change in the shared store (alias
targets, the version list) are recorded when the fixture builds them.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pytest
from mlflow import MlflowClient

from mlops_framework.common.config import DataContract, Settings, TrainingConfig
from mlops_framework.common.storage import DataStore, raw_key
from mlops_framework.registry.service import bootstrap_champion
from mlops_framework.training.data import DataLineageError, load_months, plan_batch
from mlops_framework.training.offline import evaluate_version
from mlops_framework.training.pipeline import fit_and_evaluate, train_batch
from mlops_framework.training.tracking import register
from synth import make_raw_batch, run_data_path, small_batch_contract

NAME = "nyc-green-duration"
LINEAGE_KEYS = {
    "git_commit",
    "git_dirty",
    "data_hashes",
    "train_window",
    "validation_month",
    "contract_version",
    "lock_hash",
    "variant",
    "seed",
    "feature_set_version",
}


@dataclass
class FirstRun:
    summary: Any
    challenger_alias_version: str


@dataclass
class WeakRun:
    summary: Any
    bootstrap: dict[str, Any]
    versions_after: list[str]


def _train(settings, config, store, uri, batch="2024-04", **kwargs):  # type: ignore[no-untyped-def]
    return train_batch(
        batch,
        settings=settings,
        config=config,
        store=store,
        tracking_uri=uri,
        energy=False,
        **kwargs,
    )


@pytest.fixture(scope="module")
def first_run(
    settings: Settings, small_config: TrainingConfig, synthetic_store: DataStore, tracking_uri: str
) -> FirstRun:
    """Batch 2024-04 trained against an empty registry (version 1, challenger)."""
    summary = _train(settings, small_config, synthetic_store, tracking_uri)
    alias = MlflowClient().get_model_version_by_alias(NAME, "challenger")
    return FirstRun(summary, str(alias.version))


@pytest.fixture(scope="module")
def weak_run(
    settings: Settings,
    worse_config: TrainingConfig,
    synthetic_store: DataStore,
    tracking_uri: str,
    first_run: FirstRun,
) -> WeakRun:
    """Version 1 becomes champion, then a one-tree model is trained on the same batch."""
    boot = bootstrap_champion(NAME, "1")
    summary = _train(settings, worse_config, synthetic_store, tracking_uri)
    versions = [str(v.version) for v in MlflowClient().search_model_versions(f"name = '{NAME}'")]
    return WeakRun(summary, boot, versions)


def test_initial_batch_is_registered_as_challenger(
    settings: Settings,
    small_config: TrainingConfig,
    synthetic_store: DataStore,
    first_run: FirstRun,
) -> None:
    summary = first_run.summary
    assert summary.champion_version is None
    assert summary.gate["verdict"] == "pass"
    assert summary.gate["applicable_conditions"] == ["ii", "iv"]
    assert summary.registered_version == "1"
    assert sorted(summary.rows) == ["2024-01", "2024-02", "2024-03", "2024-04"]
    assert set(summary.n_trees) == {"a", "b"}
    assert all(1 <= k <= small_config.search.max_trees for k in summary.n_trees.values())
    assert summary.metrics["challenger"]["mae"] < summary.metrics["b0"]["mae"]
    json.dumps(summary.to_dict())

    client = MlflowClient()
    assert first_run.challenger_alias_version == "1"
    mv = client.get_model_version(NAME, "1")
    assert set(mv.tags) >= LINEAGE_KEYS
    assert mv.tags["variant"] == "a"
    assert mv.tags["train_window"] == "2024-01..2024-03"
    assert mv.tags["validation_month"] == "2024-04"
    assert mv.tags["seed"] == str(small_config.seed)
    assert mv.tags["contract_version"] == settings.contract.contract_version
    hashes = json.loads(mv.tags["data_hashes"])
    assert sorted(hashes) == ["2024-01", "2024-02", "2024-03", "2024-04"]
    for month, entry in hashes.items():
        raw_sha = synthetic_store.sha256("raw", raw_key(month))
        assert entry["sha256"] == raw_sha
        assert entry["version"] == f"sha256-{raw_sha[:12]}"
        assert entry["rows"] == len(synthetic_store.read_parquet("raw", raw_key(month)))
        assert entry["dvc_md5"] is None  # ingested without DVC
    assert len(mv.tags["lock_hash"]) == 64

    run = client.get_run(summary.run_id)
    assert run.data.tags["variant"] == "a"
    assert run.data.metrics["val_mae"] == pytest.approx(summary.metrics["challenger"]["mae"])
    assert "b0_val_mae" in run.data.metrics
    assert "cost_cpu_time_s" in run.data.metrics
    artefacts = {f.path for f in client.list_artifacts(summary.run_id)}
    assert {"gate", "b0", "search", "model_state", "cost", "evaluation"} <= artefacts
    assert len(run.inputs.dataset_inputs) == 4
    child = client.get_run(summary.variant_b_run_id)
    assert child.data.tags["variant"] == "b"
    assert child.data.tags["mlflow.parentRunId"] == summary.run_id
    # variant (b) is never registered
    versions = client.search_model_versions(f"name = '{NAME}'")
    assert {v.tags["variant"] for v in versions} == {"a"}

    # the logged model reproduces the in-run evaluation through the pyfunc path
    frame = load_months(synthetic_store, plan_batch("2024-04", small_config).months_used)
    validation = next(f for m, f in frame.items() if str(m) == "2024-04")
    model = mlflow.pyfunc.load_model(f"models:/{NAME}/1")
    pred = model.predict(validation)
    mae = float(np.mean(np.abs(validation["duration_min"].to_numpy() - pred)))
    assert mae == pytest.approx(summary.metrics["challenger"]["mae"], rel=1e-12)


def test_forced_worse_challenger_is_rejected(weak_run: WeakRun) -> None:
    assert weak_run.bootstrap["reference_validation_month"] == "2024-04"
    summary = weak_run.summary  # same batch as the champion (2024-04)
    assert summary.champion_version == "1"
    assert summary.gate["verdict"] == "reject"
    assert summary.registered_version is None
    assert summary.gate["applicable_conditions"] == ["i", "ii", "iii", "iv"]
    assert summary.gate["conditions"][0]["passed"] is False
    assert weak_run.versions_after == ["1"]
    run = MlflowClient().get_run(summary.run_id)
    assert run.data.tags["gate_verdict"] == "reject"
    assert "(i) FAILED" in run.data.tags["rejection_reasons"]
    assert "champion_val_mae" in run.data.metrics


def test_forced_better_challenger_is_promoted(
    settings: Settings,
    small_config: TrainingConfig,
    synthetic_store: DataStore,
    tracking_uri: str,
    weak_run: WeakRun,
) -> None:
    weak = weak_run.summary
    # make the weak (1-tree) model of the rejected run the champion
    mv = register(weak.model_uri, NAME, {**weak.lineage, "purpose": "forced-weak-champion"})
    with pytest.raises(RuntimeError, match="already points"):
        bootstrap_champion(NAME, mv.version)
    bootstrap_champion(NAME, mv.version, force=True)
    summary = _train(
        settings, small_config, synthetic_store, tracking_uri
    )  # same batch as the champion (2024-04)
    assert summary.champion_version == str(mv.version)
    assert summary.gate["verdict"] == "pass", summary.gate["reasons"]
    assert summary.registered_version == str(int(mv.version) + 1)
    client = MlflowClient()
    assert str(client.get_model_version_by_alias(NAME, "challenger").version) == str(
        summary.registered_version
    )
    assert str(client.get_model_version_by_alias(NAME, "champion").version) == str(mv.version)


def test_no_register_flag_never_registers(
    settings: Settings, small_config: TrainingConfig, synthetic_store: DataStore,
    tracking_uri: str,
) -> None:  # fmt: skip
    before = len(MlflowClient().search_model_versions(f"name = '{NAME}'"))
    summary = _train(settings, small_config, synthetic_store, tracking_uri, batch="2024-06",
                     register=False)  # fmt: skip
    assert summary.registered_version is None
    assert len(MlflowClient().search_model_versions(f"name = '{NAME}'")) == before


def test_offline_evaluation_of_a_version(
    small_config: TrainingConfig,
    synthetic_store: DataStore,
    tracking_uri: str,
    first_run: FirstRun,
) -> None:
    result = evaluate_version(NAME, "1", "2024-06", store=synthetic_store, config=small_config)
    assert result["month"] == "2024-06"
    assert result["validation_month"] == "2024-04"
    assert result["metrics"]["mae"] > 0
    assert result["b0_metrics"]["mae"] > 0
    assert set(result["behaviour"]) >= {"passed", "decile_mean_predictions"}
    first = first_run.summary
    on_validation = evaluate_version(
        NAME, "1", "2024-04", store=synthetic_store, config=small_config
    )
    assert on_validation["metrics"]["mae"] == pytest.approx(
        first.metrics["challenger"]["mae"],
        rel=1e-12,
    )
    assert on_validation["b0_metrics"]["mae"] == pytest.approx(
        first.metrics["b0"]["mae"],
        rel=1e-12,
    )


@pytest.mark.parametrize("revalidate", [False, True], ids=["stale", "quarantined"])
def test_broken_data_chain_stops_training_before_mlflow(
    settings: Settings,
    small_config: TrainingConfig,
    contract: DataContract,
    mlflow_template_db: Path,
    tmp_path: Path,
    revalidate: bool,
) -> None:
    """A re-published validation month whose new bytes fail the contract never trains."""
    store = DataStore.local(tmp_path / "data")
    small = small_batch_contract(contract)
    for i, month in enumerate(("2024-01", "2024-02", "2024-03", "2024-04")):
        batch = make_raw_batch(month, n=1500, seed=200 + i)
        run_data_path(store, month, batch, tmp_path / "work", contract=small)
    rejected = make_raw_batch("2024-04", n=1500, seed=9, non_positive_share=0.05)
    # Re-published 2024-04 is ingested; "stale": validation and features are not re-run.
    result = run_data_path(
        store, "2024-04", rejected, tmp_path / "work", contract=small, validate=revalidate
    )
    if revalidate:
        assert result["report"].status == "fail"

    db = tmp_path / "mlflow.db"
    shutil.copyfile(mlflow_template_db, db)
    uri = f"sqlite:///{db.as_posix()}"
    with pytest.raises(DataLineageError) as info:
        _train(settings, small_config, store, uri)
    assert (info.value.month, info.value.link) == ("2024-04", "validation_report")
    client = MlflowClient(uri)
    names = {e.name for e in client.search_experiments()}
    assert settings.base.mlflow.experiment_name not in names
    assert client.search_registered_models() == []


def test_training_is_deterministic(
    small_config: TrainingConfig, synthetic_store: DataStore
) -> None:
    plan = plan_batch("2024-04", small_config)
    frames = load_months(synthetic_store, plan.months_used)
    first = fit_and_evaluate(plan, frames, small_config, seed=42)
    second = fit_and_evaluate(plan, frames, small_config, seed=42)
    for variant in ("a", "b"):
        a, b = first.variants[variant], second.variants[variant]
        assert a.metrics == b.metrics
        assert [t.inner_mae for t in a.search.trials] == [t.inner_mae for t in b.search.trials]
        assert a.predictor.booster.model_to_string() == b.predictor.booster.model_to_string()
    assert first.gate.to_dict() == second.gate.to_dict()
    other = fit_and_evaluate(plan, frames, small_config, seed=7, variants=("a",))
    assert [t.theta for t in other.challenger.search.trials] != [
        t.theta for t in first.challenger.search.trials
    ]


def test_search_category_state_is_fitted_on_inner_fit_months_only(
    small_config: TrainingConfig, synthetic_store: DataStore
) -> None:
    plan = plan_batch("2024-04", small_config)
    frames = load_months(synthetic_store, plan.months_used)
    result = fit_and_evaluate(plan, frames, small_config, seed=42, variants=("a",))
    inner = result.challenger.search.inner_state
    final = result.challenger.predictor.state
    fit_rows = sum(len(frames[m]) for m in plan.fit_months)
    window_rows = sum(len(frames[m]) for m in plan.window)
    assert inner.n_rows == fit_rows
    assert final.n_rows == window_rows
    assert result.challenger.n_trees == result.challenger.predictor.booster.num_trees()


def test_search_reports_whether_early_stopping_fired(
    small_config: TrainingConfig, synthetic_store: DataStore
) -> None:
    from mlops_framework.model.spec import FeatureSpec
    from mlops_framework.training.data import concat_months
    from mlops_framework.training.search import run_search

    plan = plan_batch("2024-04", small_config)
    frames = load_months(synthetic_store, plan.window)
    fit, stop = concat_months(frames, plan.fit_months), concat_months(frames, plan.stop_months)
    spec = FeatureSpec.for_variant("a")
    capped = small_config.model_copy(
        update={"search": small_config.search.model_copy(update={"max_trees": 3})}
    )
    result = run_search(fit, stop, spec, capped, seed=42)
    assert all(t.best_iteration <= 3 for t in result.trials)
    assert not any(t.stopped_early for t in result.trials)
    roomy = small_config.model_copy(
        update={"search": small_config.search.model_copy(update={"max_trees": 2000})}
    )
    result = run_search(fit, stop, spec, roomy, seed=42)
    assert all(t.stopped_early for t in result.trials)
    assert all(t.best_iteration < 2000 for t in result.trials)


def test_unreachable_registry_stops_training_instead_of_assuming_no_champion(
    settings: Settings,
    small_config: TrainingConfig,
    synthetic_store: DataStore,
    private_tracking_uri: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails on the old code: any registry error became "no champion" and training went on."""
    from mlflow.exceptions import MlflowException
    from mlflow.protos.databricks_pb2 import INTERNAL_ERROR

    def down(self: object, name: str) -> object:
        raise MlflowException("registry is down", error_code=INTERNAL_ERROR)

    monkeypatch.setattr(MlflowClient, "get_registered_model", down)
    with pytest.raises(MlflowException, match="registry is down"):
        _train(settings, small_config, synthetic_store, private_tracking_uri)
    monkeypatch.undo()
    assert MlflowClient(private_tracking_uri).search_registered_models() == []


def test_missing_registered_model_still_means_no_champion(
    settings: Settings,
    small_config: TrainingConfig,
    synthetic_store: DataStore,
    private_tracking_uri: str,
) -> None:
    summary = _train(settings, small_config, synthetic_store, private_tracking_uri, register=False)
    assert summary.champion_version is None
    assert summary.gate["applicable_conditions"] == ["ii", "iv"]
