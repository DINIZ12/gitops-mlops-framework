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

from mlops_framework.common.config import Settings, TrainingConfig
from mlops_framework.common.months import Month, month_range
from mlops_framework.common.storage import DataStore
from mlops_framework.features import build_training_table
from mlops_framework.features.pipeline import features_key, meta_key
from mlops_framework.ingestion.ingest import RawMeta, VersionEntry, write_meta
from synth import make_raw_batch

SYNTH_MONTHS = ("2024-01", "2024-06")
ROWS_PER_MONTH = 3000


def tiny_config(base: TrainingConfig, **search: object) -> TrainingConfig:
    """``base`` with a tiny search budget (fast tests); ``search`` overrides fields."""
    updates: dict[str, object] = {"n_configs": 2, "max_trees": 40, "early_stopping_rounds": 5}
    updates.update(search)
    return base.model_copy(
        update={"num_threads": 2, "search": base.search.model_copy(update=updates)}
    )


def write_synthetic_month(store: DataStore, month: Month, seed: int) -> None:
    """Feature table, feature metadata and raw ingest metadata of a synthetic month."""
    table = build_training_table(make_raw_batch(str(month), n=ROWS_PER_MONTH, seed=seed), month)
    store.write_parquet(table.frame, "features", features_key(month))
    store.write_json(
        {"month": str(month), "contract_version": "1.0.0", "feature_set_version": "1.0.0"},
        "features",
        meta_key(month),
    )
    sha = f"{seed:064x}"
    write_meta(
        store,
        RawMeta(
            month=str(month),
            dataset="green",
            raw_key=f"green/{month}/green_tripdata_{month}.parquet",
            current=VersionEntry(
                version=f"sha256-{sha[:12]}",
                sha256=sha,
                size_bytes=1,
                row_count=ROWS_PER_MONTH,
                source_url="synthetic",
                ingested_at="2026-01-01T00:00:00+00:00",
                dvc_md5=f"{seed:032x}",
            ),
        ),
    )


@pytest.fixture(scope="session")
def synthetic_store(tmp_path_factory: pytest.TempPathFactory) -> DataStore:
    """Local store with synthetic feature tables for 2024-01 .. 2024-06."""
    store = DataStore.local(tmp_path_factory.mktemp("synthetic") / "data")
    for i, month in enumerate(month_range(*SYNTH_MONTHS)):
        write_synthetic_month(store, month, seed=100 + i)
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
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(directory)  # default artefact root ./mlruns lands in the temporary directory
        yield uri
    mlflow.set_tracking_uri(previous)
