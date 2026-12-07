"""Registry loading path: a minimal custom pyfunc model in a temporary local MLflow store.

Two versions with different behaviour are registered and the ``champion`` alias points to
the second one; the service started with ``MODEL_VERSION=1`` must serve version 1, which
proves it loads exactly ``models:/<name>/<version>`` and never follows an alias.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

mlflow = pytest.importorskip("mlflow")

from mlops_framework.features import build_serving_frame  # noqa: E402

MODEL_NAME = "test-duration"
_MODEL_CODE = '''
"""Minimal pyfunc model with the production interface: model inputs -> raw minutes."""
import mlflow
import numpy as np


class Minimal(mlflow.pyfunc.PythonModel):
    def predict(self, context, model_input, params=None):
        distance = model_input["trip_distance"].to_numpy(dtype="float64")
        return {factor} * distance + 1.0


mlflow.models.set_model(Minimal())
'''


@pytest.fixture
def registry(tmp_path: Path, trip: dict[str, Any]) -> Iterator[str]:
    """Tracking URI of a local store with two registered versions (alias on version 2)."""
    previous = mlflow.get_tracking_uri()
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    experiment_id = mlflow.create_experiment(
        "serving-test", artifact_location=(tmp_path / "artifacts").as_uri()
    )
    example = build_serving_frame([trip, dict(trip, trip_distance=7.0, passenger_count=2)])
    signature = mlflow.models.infer_signature(example, np.array([1.0, 2.0]))
    for factor in (2.0, 5.0):
        code = tmp_path / f"model_{int(factor)}.py"
        code.write_text(_MODEL_CODE.format(factor=factor), encoding="utf-8")
        with mlflow.start_run(experiment_id=experiment_id):
            mlflow.pyfunc.log_model(
                name="model",
                python_model=str(code),
                signature=signature,
                input_example=example,
                registered_model_name=MODEL_NAME,
            )
    mlflow.MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", "2")
    try:
        yield uri
    finally:
        mlflow.set_tracking_uri(previous)


def test_serves_the_pinned_registry_version(
    registry: str, client_factory: Callable[..., Any], trip: dict[str, Any]
) -> None:
    with client_factory(
        model_source="mlflow",
        model_name=MODEL_NAME,
        model_version="1",
        mlflow_tracking_uri=registry,
        model_load_attempts=1,
    ) as c:
        ready = c.get("/ready")
        assert ready.status_code == 200, ready.json()
        response = c.post("/v1/predict", json={"trips": [trip, dict(trip, trip_distance=0.2)]})
        version = c.get("/version").json()
    assert response.status_code == 200
    body = response.json()
    assert body["model"] == {"name": MODEL_NAME, "version": "1"}
    # version 1: 2 * distance + 1 (version 2 behind the alias would give 5 * distance + 1)
    assert [p["duration_min"] for p in body["predictions"]] == pytest.approx([6.0, 1.4])
    assert version["model"]["source"] == "mlflow"
    assert version["model"]["uri"] == f"models:/{MODEL_NAME}/1"
    assert version["model"]["run_id"]


def test_unknown_registry_version_fails_cleanly(
    registry: str, client_factory: Callable[..., Any]
) -> None:
    with client_factory(
        model_source="mlflow",
        model_name=MODEL_NAME,
        model_version="99",
        mlflow_tracking_uri=registry,
        model_load_attempts=2,
        model_load_backoff_s=0.05,
    ) as c:
        ready = c.get("/ready")
        assert ready.status_code == 503
        assert ready.json()["status"] == "retrying"  # not registered yet: retried, not final
        assert c.app.state.holder.attempts >= 2  # type: ignore[attr-defined]
        assert c.get("/health").status_code == 200
