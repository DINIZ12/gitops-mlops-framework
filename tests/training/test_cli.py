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


def test_stdout_is_only_json_when_mlflow_prints_view_run_lines(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails on the old code. MLflow prints "View run" lines only for an HTTP server, so here
    its ``_log_url`` is replaced by a copy of that behaviour: it honours the real switch
    (``MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT.get()``) and prints to stdout otherwise.
    """
    from mlflow.environment_variables import MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT
    from mlflow.tracking._tracking_service.client import TrackingServiceClient

    def log_url(self: object, run_id: str) -> None:
        if MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT.get():
            return
        print(f"View run at: http://mlflow:5000/#/experiments/1/runs/{run_id}")

    monkeypatch.setattr(TrackingServiceClient, "_log_url", log_url)
    monkeypatch.setenv("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "x")
    monkeypatch.delenv("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT")  # absent, restored afterwards
    result = runner.invoke(app, ["training", "run", "--batch", "2024-04", "--no-energy"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["registered_version"] == "1"
    evaluated = runner.invoke(app, ["training", "evaluate", "--version", "1", "--month", "2024-06"])
    assert evaluated.exit_code == 0, evaluated.output
    assert json.loads(evaluated.stdout)["version"] == "1"
    shown = runner.invoke(app, ["registry", "show"])
    assert shown.exit_code == 0, shown.output
    assert json.loads(shown.stdout)["exists"] is True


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
    assert report["lineage"]["data_hashes"]["match"] is True
    assert report["lineage"]["data_hashes"]["chain"] == {"ok": True}


def test_compare_data_hashes_recomputes_from_the_raw_files(synthetic_store: DataStore) -> None:
    from mlops_framework.common.months import Month
    from mlops_framework.training.data import verify_data_chain

    script = _load_script()
    months = [Month.parse("2024-01"), Month.parse("2024-02")]
    recorded = verify_data_chain(synthetic_store, months)
    same = script.compare_data_hashes(recorded, synthetic_store)
    assert same["match"] is True
    assert same["current"] == recorded

    # A version registered without hashes never matches, nor does a month without raw file.
    nulls = {m: {**v, "sha256": None} for m, v in recorded.items()}
    assert script.compare_data_hashes(nulls, synthetic_store)["match"] is False
    other = {**recorded, "2024-02": {**recorded["2024-02"], "sha256": "0" * 64}}
    result = script.compare_data_hashes(other, synthetic_store)
    assert result["match"] is False
    assert result["sha256_match"] == {"2024-01": True, "2024-02": False}
    gone = script.compare_data_hashes({"2030-01": {"sha256": "0" * 64}}, synthetic_store)
    assert gone["match"] is False
    assert gone["current"]["2030-01"]["sha256"] is None
    assert gone["chain"]["ok"] is False
    assert gone["chain"]["link"] == "raw"
    assert script.compare_data_hashes({}, synthetic_store)["match"] is False


def test_reproducibility_script_reports_a_broken_data_chain_cleanly(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    trained = runner.invoke(app, ["training", "run", "--batch", "2024-04", "--no-energy"])
    assert trained.exit_code == 0, trained.output
    empty = cli_env / "empty-data"
    empty.mkdir()
    monkeypatch.setenv("MLOPS_STORAGE_ROOT", str(empty))
    capsys.readouterr()
    code = _load_script().main(["--version", "1", "--no-energy", "--allow-mismatch"])
    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    assert captured.err.count("error: data lineage") == 1
    assert "Traceback" not in captured.err


def test_lineage_mismatch_still_writes_the_output(cli_env: Path) -> None:
    trained = runner.invoke(app, ["training", "run", "--batch", "2024-04", "--no-energy"])
    assert trained.exit_code == 0, trained.output
    out = cli_env / "repro.json"
    out.write_text(json.dumps({"pr10_met": True, "lineage_mismatches": []}), encoding="utf-8")
    training_yaml = cli_env / "configs" / "training.yaml"
    training = yaml.safe_load(training_yaml.read_text("utf-8"))
    training["num_threads"] = 3  # the configuration hash no longer matches
    training_yaml.write_text(yaml.safe_dump(training), encoding="utf-8")

    script = _load_script()
    code = script.main(["--version", "1", "--no-energy", "--output", str(out)])
    report = json.loads(out.read_text("utf-8"))
    assert code == 2
    assert report["lineage_mismatches"] == ["training_config_sha256"]
    assert report["result"] == "not retrained: lineage mismatch"
    assert report["pr10_met"] is None
