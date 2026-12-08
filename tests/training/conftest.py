"""Fixtures for the training tests: synthetic feature store, tiny config, local MLflow store.

A fresh MLflow store is a SQLite file; creating its tables takes several seconds on Windows,
so one empty template database is built per session and copied for every module.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path

import mlflow
import pytest
import yaml

from mlops_framework.common.config import DataContract, Settings, TrainingConfig
from mlops_framework.common.months import Month, month_range
from mlops_framework.common.storage import DataStore
from mlops_framework.training.tracking import ARTIFACT_LOCATION_ENV
from synth import make_raw_batch, run_data_path, small_batch_contract

SYNTH_MONTHS = ("2024-01", "2024-06")
ROWS_PER_MONTH = 3000


def tiny_config(base: TrainingConfig, **search: object) -> TrainingConfig:
    """``base`` with a tiny search budget (fast tests); ``search`` overrides fields."""
    updates: dict[str, object] = {"n_configs": 2, "max_trees": 40, "early_stopping_rounds": 5}
    updates.update(search)
    return base.model_copy(
        update={"num_threads": 2, "search": base.search.model_copy(update=updates)}
    )


def write_synthetic_month(
    store: DataStore, month: Month, seed: int, work_dir: Path, contract: DataContract
) -> None:
    """Run the real data path (ingest, validate, features) on a synthetic month."""
    batch = make_raw_batch(str(month), n=ROWS_PER_MONTH, seed=seed)
    result = run_data_path(store, str(month), batch, work_dir, contract=contract)
    assert result["features_meta"] is not None, result["report"].failures


@pytest.fixture(scope="session")
def synthetic_store(tmp_path_factory: pytest.TempPathFactory, contract: DataContract) -> DataStore:
    """Local store with ingested, validated and featurised synthetic months 2024-01 .. 2024-06."""
    root = tmp_path_factory.mktemp("synthetic")
    store = DataStore.local(root / "data")
    small = small_batch_contract(contract)
    for i, month in enumerate(month_range(*SYNTH_MONTHS)):
        write_synthetic_month(store, month, 100 + i, root / "work", small)
    return store


@pytest.fixture(scope="session")
def small_config(training_config: TrainingConfig) -> TrainingConfig:
    """The repository training config with a tiny search budget."""
    return tiny_config(training_config)


@pytest.fixture(scope="session")
def worse_config(training_config: TrainingConfig) -> TrainingConfig:
    """A deliberately weak model: one configuration, one tree."""
    return tiny_config(training_config, n_configs=1, max_trees=1, early_stopping_rounds=1)


@pytest.fixture(scope="session")
def settings(config_dir: Path) -> Settings:
    return Settings(config_dir)


@pytest.fixture(scope="session")
def mlflow_template_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """An empty MLflow SQLite database with all tables created."""
    path = tmp_path_factory.mktemp("mlflow-template") / "mlflow.db"
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{path.as_posix()}")
    mlflow.search_experiments()  # creates the tables
    mlflow.set_tracking_uri(previous)
    return path


def fresh_tracking_uri(template: Path, directory: Path) -> str:
    """Copy the template database into ``directory``; return its tracking URI."""
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "mlflow.db"
    shutil.copyfile(template, target)
    return f"sqlite:///{target.as_posix()}"


@pytest.fixture(scope="module")
def tracking_uri(
    mlflow_template_db: Path, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[str]:
    """A fresh, empty MLflow store for one test module (artefacts next to it)."""
    directory = tmp_path_factory.mktemp("mlflow")
    uri = fresh_tracking_uri(mlflow_template_db, directory)
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(uri)  # the module never depends on a test that ran before it
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(directory)  # default artefact root ./mlruns lands in the temporary directory
        yield uri
    mlflow.set_tracking_uri(previous)


@pytest.fixture
def private_tracking_uri(
    mlflow_template_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[str]:
    """A fresh MLflow store for one test, set as the tracking URI and restored afterwards."""
    uri = fresh_tracking_uri(mlflow_template_db, tmp_path / "mlflow-store")
    monkeypatch.chdir(tmp_path)
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(uri)
    yield uri
    mlflow.set_tracking_uri(previous)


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
