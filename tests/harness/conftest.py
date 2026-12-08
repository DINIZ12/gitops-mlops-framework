"""Fixtures of the harness tests: small synthetic months and a harness context."""

from __future__ import annotations

import shutil
from collections.abc import Callable, Iterator
from pathlib import Path

import lightgbm as lgb
import mlflow
import pandas as pd
import pytest

from harness.env import HarnessContext
from harness.frames import AlignedMonth, aligned_from_raw
from mlops_framework.common.config import DataContract, ServingConfig, TrainingConfig
from mlops_framework.common.storage import DataStore, raw_key
from mlops_framework.features import TARGET, build_training_table
from mlops_framework.features.pipeline import features_key
from mlops_framework.model import CategoryState, DurationPredictor, FeatureSpec
from mlops_framework.training.tracking import configure, log_duration_model, register
from synth import make_raw_batch

NAME = "nyc-green-duration"
MONTHS = ("2024-01", "2024-02", "2024-03", "2024-04")


@pytest.fixture
def tiny_training(training_config: TrainingConfig) -> TrainingConfig:
    """Production configuration with a tiny search budget and two threads."""
    search = training_config.search.model_copy(
        update={"n_configs": 2, "max_trees": 30, "early_stopping_rounds": 5}
    )
    return training_config.model_copy(update={"num_threads": 2, "search": search})


@pytest.fixture
def synthetic_raw() -> pd.DataFrame:
    """A 2023-era synthetic raw batch for 2024-04 (3,000 rows)."""
    return make_raw_batch("2024-04", n=3000, seed=11)


@pytest.fixture
def aligned(synthetic_raw: pd.DataFrame, contract: DataContract) -> AlignedMonth:
    """Aligned request/feature view of the synthetic month."""
    return aligned_from_raw(synthetic_raw, "2024-04", contract)


@pytest.fixture
def make_context(
    tmp_path: Path,
    tiny_training: TrainingConfig,
    contract: DataContract,
    serving_config: ServingConfig,
) -> Callable[..., HarnessContext]:
    """Factory of a harness context on a local store with four synthetic months."""

    def build(*, with_data: bool = True, force: bool = False) -> HarnessContext:
        store = DataStore.local(tmp_path / "data")
        if with_data:
            for i, month in enumerate(MONTHS):
                raw = make_raw_batch(month, n=2500, seed=100 + i)
                store.write_parquet(raw, "raw", raw_key(month))
                table = build_training_table(raw, month, contract=contract).frame
                store.write_parquet(table, "features", features_key(month))
        return HarnessContext(
            store=store,
            config=tiny_training,
            contract=contract,
            serving=serving_config,
            reports_dir=tmp_path / "reports",
            cache_dir=tmp_path / "cache",
            scenarios_dir=tmp_path / "scenarios",
            force=force,
        )

    return build


# MLflow store and a tiny registered model for the faulty-version tests (same recipe as
# tests/registry/conftest.py; conftest files are not imported across folders).
@pytest.fixture(scope="session")
def _template_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("registry-template") / "mlflow.db"
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{path.as_posix()}")
    mlflow.search_experiments()
    mlflow.set_tracking_uri(previous)
    return path


@pytest.fixture
def registry_uri(
    _template_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[str]:
    """A fresh MLflow store (copied from the template); also exported for the CLI."""
    target = tmp_path / "mlflow.db"
    shutil.copyfile(_template_db, target)
    uri = f"sqlite:///{target.as_posix()}"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLOPS_MLFLOW_TRACKING_URI", uri)
    previous = mlflow.get_tracking_uri()
    configure(uri, "registry-tests")
    yield uri
    mlflow.set_tracking_uri(previous)


@pytest.fixture(scope="session")
def tiny_model() -> tuple[DurationPredictor, object]:
    """A 5-tree model and the frame it was fitted on."""
    frame = build_training_table(make_raw_batch("2024-02", n=1500, seed=4), "2024-02").frame
    spec = FeatureSpec.for_variant("a")
    state = CategoryState.fit(frame, spec.categorical)
    booster = lgb.train(
        {"objective": "l1", "verbosity": -1, "num_threads": 1, "seed": 1},
        lgb.Dataset(state.transform(frame, spec.inputs), frame[TARGET]),
        num_boost_round=5,
    )
    return DurationPredictor(booster, state, spec), frame


@pytest.fixture
def add_version(
    registry_uri: str, tiny_model: tuple[DurationPredictor, object]
) -> Callable[..., str]:
    """Log the tiny model in a run with ``val_mae`` and register it; return the version."""
    predictor, frame = tiny_model

    def _add(val_mae: float | None = 5.0, month: str = "2024-02") -> str:
        with mlflow.start_run():
            if val_mae is not None:
                mlflow.log_metric("val_mae", val_mae)
            logged = log_duration_model(predictor, frame)  # type: ignore[arg-type]
        tags = {"variant": "a", "validation_month": month, "train_window": "2023-11..2024-01"}
        mv = register(logged.model_uri, NAME, tags, alias="challenger")
        return str(mv.version)

    return _add
