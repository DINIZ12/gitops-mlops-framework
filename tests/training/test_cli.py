"""``mlops training run`` and ``mlops training evaluate`` on synthetic data."""

from __future__ import annotations

import importlib.util
import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import mlflow
import pytest
import yaml
from typer.testing import CliRunner

from mlops_framework.cli import app
from mlops_framework.common.storage import DataStore
from mlops_framework.training.tracking import ARTIFACT_LOCATION_ENV, configure

runner = CliRunner()


@pytest.fixture
def cli_env(
    config_dir: Path,
    synthetic_store: DataStore,
    mlflow_template_db: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Path]:
    """Config dir with a tiny search budget, synthetic data and a fresh MLflow store."""
    configs = tmp_path / "configs"
    shutil.copytree(config_dir, configs)
    training = yaml.safe_load((configs / "training.yaml").read_text("utf-8"))
    training["num_threads"] = 2
    training["search"].update({"n_configs": 2, "max_trees": 40, "early_stopping_rounds": 5})
    (configs / "training.yaml").write_text(yaml.safe_dump(training), encoding="utf-8")
    db = tmp_path / "mlflow.db"
    shutil.copyfile(mlflow_template_db, db)
    root = synthetic_store.stage_roots["features"].rsplit("/", 1)[0]
    monkeypatch.setenv("MLOPS_CONFIG_DIR", str(configs))
    monkeypatch.setenv("MLOPS_STORAGE_ROOT", root)
    monkeypatch.setenv("MLOPS_MLFLOW_TRACKING_URI", f"sqlite:///{db.as_posix()}")
    monkeypatch.setenv(ARTIFACT_LOCATION_ENV, str(tmp_path / "mlartifacts"))
    monkeypatch.chdir(tmp_path)
    previous = mlflow.get_tracking_uri()
    yield tmp_path
    mlflow.set_tracking_uri(previous)


def test_run_then_evaluate(cli_env: Path) -> None:
    out = cli_env / "summary.json"
    result = runner.invoke(
        app, ["training", "run", "--batch", "2024-04", "--no-energy", "--output", str(out)]
    )
    assert result.exit_code == 0, result.output
    summary = json.loads(out.read_text("utf-8"))
    assert summary["registered_version"] == "1"
    assert summary["cost"]["energy_kwh"] is None
    assert summary["cost"]["energy_error"] == "energy tracking disabled"
    # artefacts went to the configured location, not into ./mlruns
    assert any((cli_env / "mlartifacts").rglob("booster.txt"))
    assert not (cli_env / "mlruns").exists()

    evaluated = runner.invoke(app, ["training", "evaluate", "--version", "1", "--month", "2024-06"])
    assert evaluated.exit_code == 0, evaluated.output
    data = json.loads(evaluated.stdout)
    assert data["month"] == "2024-06"
    assert data["version"] == "1"
    assert data["metrics"]["n"] > 0
    assert "relative_improvement_over_b0" in data


def test_run_with_seed_and_no_register(cli_env: Path) -> None:
    result = runner.invoke(
        app, ["training", "run", "--batch", "2024-04", "--seed", "7", "--no-register",
              "--no-energy"],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    summary = json.loads(result.stdout)
    assert summary["seed"] == 7
    assert summary["lineage"]["seed"] == "7"
    assert summary["registered_version"] is None


def test_configure_uses_existing_experiment(cli_env: Path) -> None:
    tracking = (cli_env / "mlflow.db").as_posix()
    first = configure(f"sqlite:///{tracking}", "exp-x")
    assert configure(f"sqlite:///{tracking}", "exp-x") == first
    location = mlflow.get_experiment(first).artifact_location
    assert location.startswith("file:")
    assert "mlartifacts" in location


def _load_script() -> ModuleType:
    path = Path(__file__).resolve().parents[2] / "scripts" / "check_reproducibility.py"
    spec = importlib.util.spec_from_file_location("check_reproducibility", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_compare_metrics_tolerance() -> None:
    script = _load_script()
    result = script.compare_metrics(
        {"val_mae": 4.0, "val_rmse": 6.0, "cost_cpu_time_s": 10.0, "only_old": 1.0},
        {"val_mae": 4.0, "val_rmse": 6.1, "cost_cpu_time_s": 99.0},
        0.01,
    )
    assert result["n_metrics"] == 2  # cost metrics are not compared
    assert result["n_identical"] == 1
    assert result["metrics"]["val_rmse"]["rel_diff"] == pytest.approx(0.1 / 6.0)
    assert not result["all_within_tolerance"]
    assert result["only_in_recorded"] == ["only_old"]


def test_reproducibility_script_end_to_end(cli_env: Path) -> None:
    trained = runner.invoke(app, ["training", "run", "--batch", "2024-04", "--no-energy"])
    assert trained.exit_code == 0, trained.output
    script = _load_script()
    out = cli_env / "repro.json"
    code = script.main(["--version", "1", "--no-energy", "--output", str(out)])
    report = json.loads(out.read_text("utf-8"))
    assert code == 0
    assert report["lineage_mismatches"] == []
    assert report["pr10_met"] is True
    assert report["comparison"]["max_abs_rel_diff"] == 0.0
    assert report["booster_sha256"]["identical"] is True
