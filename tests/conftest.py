"""Shared fixtures: configs, data stores and synthetic batches (all offline)."""

from __future__ import annotations

import os
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import pandas as pd
import pytest

from mlops_framework.common.config import (
    BaseConfig,
    DataContract,
    ServingConfig,
    TrainingConfig,
    load_base_config,
    load_data_contract,
    load_serving_config,
    load_training_config,
)
from mlops_framework.common.storage import DataStore
from synth import make_raw_batch

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
MIRROR_ENV = "TLC_MIRROR"


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never see the developer's MLOPS_* overrides."""
    for key in list(os.environ):
        if key.startswith("MLOPS_"):
            monkeypatch.delenv(key, raising=False)


#: MLflow's default stores; a test that falls through to them writes into the repository.
_MLFLOW_STRAYS = ("mlflow.db", "mlruns")


@pytest.fixture(scope="session")
def _strays_before_session() -> frozenset[str]:
    return frozenset(name for name in _MLFLOW_STRAYS if (REPO_ROOT / name).exists())


@pytest.fixture(autouse=True)
def _no_mlflow_files_in_repository_root(_strays_before_session: frozenset[str]) -> Iterator[None]:
    """Fail the test that makes MLflow write ``mlflow.db`` or ``mlruns/`` into the repository root.

    Files that existed before the session started are not blamed on any test.
    """
    yield
    created = [
        name
        for name in _MLFLOW_STRAYS
        if name not in _strays_before_session and (REPO_ROOT / name).exists()
    ]
    if created:
        pytest.fail(
            f"this test created {created} in the repository root: it used MLflow's default "
            "store; set the tracking URI to a temporary store (see tests/training/conftest.py)",
            pytrace=False,
        )


@pytest.fixture(scope="session")
def config_dir() -> Path:
    return CONFIG_DIR


@pytest.fixture(scope="session")
def contract() -> DataContract:
    return load_data_contract(CONFIG_DIR)


@pytest.fixture(scope="session")
def training_config() -> TrainingConfig:
    return load_training_config(CONFIG_DIR)


@pytest.fixture(scope="session")
def serving_config() -> ServingConfig:
    return load_serving_config(CONFIG_DIR)


@pytest.fixture
def base_config() -> BaseConfig:
    return load_base_config(CONFIG_DIR, apply_env=False)


@pytest.fixture
def tmp_store(tmp_path: Path) -> DataStore:
    """Local data store under a fresh temporary directory."""
    return DataStore.local(tmp_path / "data")


@pytest.fixture
def memory_store() -> Iterator[DataStore]:
    """Data store on fsspec's in-memory filesystem, removed afterwards."""
    store = DataStore.memory(f"/test-{uuid.uuid4().hex}")
    yield store
    root = store.stage_roots["raw"].rsplit("/", 1)[0]
    if store.fs.exists(root):
        store.fs.rm(root, recursive=True)


@pytest.fixture
def make_batch() -> Callable[..., pd.DataFrame]:
    """The synthetic batch factory (:func:`synth.make_raw_batch`)."""
    return make_raw_batch


@pytest.fixture
def raw_batch_2023() -> pd.DataFrame:
    """A default 2023-era synthetic batch for March 2024 (5,000 rows)."""
    return make_raw_batch("2024-03", n=5000, seed=1, era="2023")


@pytest.fixture
def raw_batch_2026() -> pd.DataFrame:
    """A 2026-era synthetic batch with a 15 % joint missing block."""
    return make_raw_batch("2026-08", n=5000, seed=2, era="2026", null_share=0.15)


@pytest.fixture(scope="session")
def tlc_mirror() -> Path:
    """Root of a local TLC mirror (``$TLC_MIRROR``); skips the test when unset."""
    value = os.environ.get(MIRROR_ENV)
    if not value or not Path(value).is_dir():
        pytest.skip(f"set {MIRROR_ENV} to a local TLC mirror to run this test")
    return Path(value)
