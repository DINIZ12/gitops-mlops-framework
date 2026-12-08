"""Fixtures for the monitoring tests: synthetic feature tables, prediction-log objects, MLflow.

Helpers are fixtures (``tests/conftest.py`` rule: never import a per-folder conftest). The
MLflow store is a copy of a per-session SQLite template, as in the training tests.
"""

from __future__ import annotations

import gzip
import json
import shutil
from collections.abc import Callable, Iterator, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import pytest

from mlops_framework.common.config import MonitoringConfig, load_monitoring_config
from mlops_framework.common.storage import DataStore
from mlops_framework.features import build_training_table
from mlops_framework.features.columns import UNKNOWN
from mlops_framework.features.pipeline import features_key
from synth import make_raw_batch

MODEL = "nyc-green-duration"


@pytest.fixture(scope="session")
def monitoring_config(config_dir: Path) -> MonitoringConfig:
    return load_monitoring_config(config_dir, apply_env=False)


@pytest.fixture(scope="session")
def small_window_config(monitoring_config: MonitoringConfig) -> MonitoringConfig:
    """The repository config with ``min_window_rows`` 100 (small synthetic windows)."""
    drift = monitoring_config.drift.model_copy(update={"min_window_rows": 100})
    return monitoring_config.model_copy(update={"drift": drift})


@pytest.fixture(scope="session")
def feature_table() -> pd.DataFrame:
    """Feature table of a synthetic month 2024-01 (about 2,700 rows)."""
    return build_training_table(make_raw_batch("2024-01", n=3000, seed=11), "2024-01").frame


@pytest.fixture
def write_features() -> Callable[[DataStore, str, pd.DataFrame], None]:
    def _write(store: DataStore, month: str, frame: pd.DataFrame) -> None:
        store.write_parquet(frame, "features", features_key(month))

    return _write


def _code(value: str) -> int | None:
    return None if value == UNKNOWN else int(value)


def requests_from_features(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Request fields that reproduce the model inputs of feature-table rows."""
    out = []
    for row in frame.itertuples(index=False):
        passengers = None if np.isnan(row.passenger_count) else int(row.passenger_count)
        out.append(
            {
                "pickup_datetime": pd.Timestamp(row.pickup_datetime).isoformat(),
                "PULocationID": int(row.PULocationID),
                "DOLocationID": int(row.DOLocationID),
                "trip_distance": float(row.trip_distance),
                "VendorID": int(row.VendorID),
                "passenger_count": passengers,
                "RatecodeID": _code(row.RatecodeID),
                "trip_type": _code(row.trip_type),
            }
        )
    return out


@pytest.fixture
def to_requests() -> Callable[[pd.DataFrame], list[dict[str, Any]]]:
    return requests_from_features


def log_record(
    inputs: dict[str, Any],
    *,
    prediction: float = 10.0,
    version: str = "1",
    request_id: str = "r",
    trip_index: int = 0,
    ts: str = "2024-01-01T00:00:00+00:00",
    traffic_class: str | None = "live",
    writer_id: str | None = "w1",
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "ts": ts,
        "request_id": request_id,
        "trip_index": trip_index,
        "inputs": inputs,
        "prediction_raw": prediction,
        "prediction": prediction,
        "clipped": False,
        "model_name": MODEL,
        "model_version": version,
    }
    if traffic_class is not None:
        record["traffic_class"] = traffic_class
    if writer_id is not None:
        record["writer_id"] = writer_id
    return record


@pytest.fixture
def make_record() -> Callable[..., dict[str, Any]]:
    return log_record


@pytest.fixture
def write_log() -> Callable[..., str]:
    """Write one gzip JSON-lines object to the stage ``predictions``; return its key."""

    def _write(
        store: DataStore,
        day: date | str,
        records: Sequence[dict[str, Any] | str],
        *,
        version: str = "1",
        writer: str = "w1",
        seq: int = 1,
        prefix: str = "green",
    ) -> str:
        day_text = day if isinstance(day, str) else day.isoformat()
        stamp = day_text.replace("-", "") + "T000000000000Z"
        key = f"{prefix}/dt={day_text}/model_version={version}/{writer}-{stamp}-{seq:06d}.jsonl.gz"
        lines = [r if isinstance(r, str) else json.dumps(r) for r in records]
        store.write_bytes("predictions", key, gzip.compress(("\n".join(lines) + "\n").encode()))
        return key

    return _write


# --------------------------------------------------------------------------- MLflow
@pytest.fixture(scope="session")
def monitoring_template_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("monitoring-template") / "mlflow.db"
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{path.as_posix()}")
    mlflow.search_experiments()
    mlflow.set_tracking_uri(previous)
    return path


@pytest.fixture
def mlflow_env(
    monitoring_template_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[dict[str, str]]:
    """A fresh MLflow store and a local data root, exported as ``MLOPS_*`` for the CLI."""
    target = tmp_path / "mlflow.db"
    shutil.copyfile(monitoring_template_db, target)
    uri = f"sqlite:///{target.as_posix()}"
    root = tmp_path / "data"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLOPS_MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLOPS_STORAGE_KIND", "local")
    monkeypatch.setenv("MLOPS_STORAGE_ROOT", str(root))
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(uri)
    yield {"uri": uri, "root": str(root)}
    mlflow.set_tracking_uri(previous)
