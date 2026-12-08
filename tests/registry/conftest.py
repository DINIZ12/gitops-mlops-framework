"""Fixtures for the registry tests: a temporary MLflow store with registered versions."""

from __future__ import annotations

import shutil
from collections.abc import Callable, Iterator
from pathlib import Path

import lightgbm as lgb
import mlflow
import pytest

from mlops_framework.features import TARGET, build_training_table
from mlops_framework.model import CategoryState, DurationPredictor, FeatureSpec
from mlops_framework.training.tracking import configure, log_duration_model, register
from synth import make_raw_batch

NAME = "nyc-green-duration"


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


class FakePublisher:
    """Stands in for ``mlops monitoring publish-reference``: records calls, can fail."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.error: Exception | None = None

    def __call__(self, version: str) -> dict[str, object]:
        self.calls.append(version)
        if self.error is not None:
            raise self.error
        return {"key": f"{NAME}/v{version}/reference.parquet", "written": True}


@pytest.fixture
def fake_publisher(monkeypatch: pytest.MonkeyPatch) -> FakePublisher:
    """Replace the reference publisher of the registry commands."""
    publisher = FakePublisher()
    monkeypatch.setattr("mlops_framework.registry.cli.reference_publisher", lambda: publisher)
    return publisher
