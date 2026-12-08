"""Fixtures for the model API tests (offline; dummy model unless a test says otherwise)."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from model_api.app import create_app
from model_api.model import Loader
from model_api.settings import ServiceSettings

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = REPO_ROOT / "configs"
_ENV_VARS = (
    "MODEL_SOURCE",
    "MODEL_NAME",
    "MODEL_VERSION",
    "MLFLOW_TRACKING_URI",
    "MODEL_LOAD_ATTEMPTS",
    "MODEL_LOAD_BACKOFF_S",
    "PREDICTION_LOG_SINK",
    "PREDICTION_LOG_PATH",
    "PREDICTION_LOG_S3_BUCKET",
    "PREDICTION_LOG_S3_PREFIX",
    "PREDICTION_LOG_S3_ENDPOINT_URL",
    "PREDICTION_LOG_S3_REGION",
    "PREDICTION_LOG_FLUSH_SECONDS",
    "PREDICTION_LOG_FLUSH_RECORDS",
    "PREDICTION_LOG_MAX_PENDING_RECORDS",
    "PREDICTION_LOG_WRITER_ID",
    "GIT_COMMIT",
    "BUILD_DATE",
    "IMAGE_TAG",
    "LOG_LEVEL",
    "LOG_FORMAT",
)

ClientFactory = Callable[..., Any]


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """The developer's environment never leaks into the service settings."""
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def trip() -> dict[str, Any]:
    """A valid trip with only the required fields (weekday midday, off-peak)."""
    return {
        "pickup_datetime": "2026-08-12T11:15:00",
        "PULocationID": 74,
        "DOLocationID": 236,
        "trip_distance": 2.5,
        "VendorID": 2,
    }


@pytest.fixture
def log_path(tmp_path: Path) -> Path:
    return tmp_path / "logs" / "predictions.jsonl"


@pytest.fixture
def make_settings(log_path: Path) -> Callable[..., ServiceSettings]:
    def make(**overrides: Any) -> ServiceSettings:
        values: dict[str, Any] = {
            "model_source": "dummy",
            "prediction_log_sink": "file",
            "prediction_log_path": str(log_path),
            "model_load_backoff_s": 0.0,
        }
        values.update(overrides)
        return ServiceSettings(**values)

    return make


def wait_until(predicate: Callable[[], bool], timeout: float = 10.0) -> bool:
    """Poll ``predicate`` until it is true or ``timeout`` seconds have passed."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


@pytest.fixture
def client_factory(make_settings: Callable[..., ServiceSettings]) -> ClientFactory:
    """``client_factory(loader=None, wait_ready=True, **settings)`` -> context manager."""

    @contextmanager
    def factory(
        loader: Loader | None = None, *, wait_ready: bool = True, **overrides: Any
    ) -> Iterator[TestClient]:
        app = create_app(make_settings(**overrides), loader=loader, config_dir=CONFIG_DIR)
        with TestClient(app) as client:
            if wait_ready:
                assert app.state.holder.wait(10), "model loader did not finish"
            yield client

    return factory


@pytest.fixture
def client(client_factory: ClientFactory) -> Iterator[TestClient]:
    """A started app with the dummy model loaded."""
    with client_factory() as c:
        yield c


def read_prediction_log(path: Path) -> list[dict[str, Any]]:
    """Records of the JSON-lines prediction log."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def prediction_log_reader() -> Callable[[Path], list[dict[str, Any]]]:
    return read_prediction_log


@pytest.fixture
def waiter() -> Callable[..., bool]:
    return wait_until
