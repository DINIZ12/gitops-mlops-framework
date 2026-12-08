"""Faulty model versions: registration, list/remove, separate-process load, model API."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlflow
import pytest
from fastapi.testclient import TestClient

from harness import faults
from mlops_framework.features import build_serving_frame
from model_api.app import create_app
from model_api.model import default_loader
from model_api.settings import ServiceSettings

NAME = "nyc-green-duration"
REPO = Path(__file__).resolve().parents[2]

TRIP = {
    "pickup_datetime": "2024-02-12T11:15:00",
    "PULocationID": 74,
    "DOLocationID": 236,
    "trip_distance": 2.5,
    "VendorID": 2,
}

CHILD = textwrap.dedent(
    """
    import importlib.util, json, sys, time
    if importlib.util.find_spec("harness") is not None:
        print("HARNESS IMPORTABLE")
        sys.exit(3)
    import mlflow
    import pandas as pd
    mlflow.set_tracking_uri(sys.argv[1])
    model = mlflow.pyfunc.load_model(sys.argv[2])
    frame = pd.read_pickle(sys.argv[3])
    started = time.perf_counter()
    try:
        out = model.predict(frame)
    except Exception as exc:
        print(json.dumps({"error": type(exc).__name__ + ": " + str(exc)}))
        sys.exit(0)
    print(json.dumps({"seconds": time.perf_counter() - started, "values": [float(v) for v in out]}))
    """
)


@pytest.fixture
def source(add_version: Any) -> str:
    version = add_version()
    mlflow.MlflowClient().set_registered_model_alias(NAME, "champion", version)
    return version


def _serving_frame(frame_rows: int = 3) -> Any:
    rows = [dict(TRIP, trip_distance=1.0 + i, PULocationID=74 + i) for i in range(frame_rows)]
    return build_serving_frame(rows)


def _run_child(registry_uri: str, uri: str, frame: Any, tmp_path: Path) -> dict[str, Any]:
    frame_file = tmp_path / "frame.pkl"
    frame.to_pickle(frame_file)
    script = tmp_path / "child.py"
    script.write_text(CHILD, encoding="utf-8")
    workdir = tmp_path / "elsewhere"
    workdir.mkdir(exist_ok=True)
    env = {k: v for k, v in __import__("os").environ.items() if not k.startswith("PYTHON")}
    done = subprocess.run(
        [sys.executable, "-I", str(script), registry_uri, uri, str(frame_file)],
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, (done.stdout, done.stderr[-2000:])
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_register_failing_and_slow(registry_uri: str, source: str) -> None:
    failing = faults.register_faulty_version(kind="failing", from_version=int(source))
    slow = faults.register_faulty_version(
        kind="slow", from_version=int(source), delay_ms=120, alias="challenger"
    )
    client = mlflow.MlflowClient()
    assert failing["version"] != int(source) != slow["version"]
    assert failing["alias_set"] is False
    assert slow["alias"] == "challenger"
    tags = dict(client.get_model_version(NAME, str(failing["version"])).tags)
    assert tags == {
        "harness_fault": "failing",
        "fault_source_version": source,
        "registered_by": "harness",
    }
    slow_tags = dict(client.get_model_version(NAME, str(slow["version"])).tags)
    assert slow_tags["fault_delay_ms"] == "120"
    assert slow_tags["harness_fault"] == "slow"
    model = client.get_registered_model(NAME)
    assert str(model.aliases["challenger"]) == str(slow["version"])
    assert str(model.aliases["champion"]) == source
    run = client.get_run(failing["run_id"])
    experiment = client.get_experiment(run.info.experiment_id)
    assert experiment.name == "nyc-green-duration-harness-faults"
    assert experiment.name != "registry-tests"
    # same signature as the source
    src_sig = mlflow.models.get_model_info(f"models:/{NAME}/{source}").signature
    new_sig = mlflow.models.get_model_info(f"models:/{NAME}/{failing['version']}").signature
    assert src_sig == new_sig
    assert [row["version"] for row in faults.list_faulty_versions()] == [
        failing["version"],
        slow["version"],
    ]
    assert faults.list_faulty_versions()[1]["aliases"] == ["challenger"]


def test_remove_rules(registry_uri: str, source: str) -> None:
    slow = faults.register_faulty_version(kind="slow", from_version=int(source), alias="challenger")
    with pytest.raises(faults.FaultError, match="not a faulty version"):
        faults.remove_faulty_version(int(source))
    client = mlflow.MlflowClient()
    client.set_registered_model_alias(NAME, "champion", str(slow["version"]))
    with pytest.raises(faults.FaultError, match="champion"):
        faults.remove_faulty_version(slow["version"])
    client.delete_registered_model_alias(NAME, "champion")
    result = faults.remove_faulty_version(slow["version"])
    assert result["aliases_removed"] == ["challenger"]
    assert faults.list_faulty_versions() == []
    assert "challenger" not in client.get_registered_model(NAME).aliases


def test_loads_without_harness_in_a_separate_process(
    registry_uri: str, source: str, tmp_path: Path
) -> None:
    frame = _serving_frame()
    failing = faults.register_faulty_version(kind="failing", from_version=int(source))
    slow = faults.register_faulty_version(kind="slow", from_version=int(source), delay_ms=400)
    base = _run_child(registry_uri, f"models:/{NAME}/{source}", frame, tmp_path)
    assert "values" in base
    bad = _run_child(registry_uri, f"models:/{NAME}/{failing['version']}", frame, tmp_path)
    assert "FaultInjectedError" in bad["error"]
    late = _run_child(registry_uri, f"models:/{NAME}/{slow['version']}", frame, tmp_path)
    assert late["values"] == base["values"]
    assert late["seconds"] >= 0.4


@contextmanager
def _client_for(registry_uri: str, version: int, tmp_path: Path) -> Iterator[TestClient]:
    settings = ServiceSettings(
        model_source="mlflow",
        model_name=NAME,
        model_version=str(version),
        mlflow_tracking_uri=registry_uri,
        model_load_attempts=1,
        model_load_backoff_s=0.0,
        prediction_log_sink="file",
        prediction_log_path=str(tmp_path / f"log{version}.jsonl"),
    )
    app = create_app(settings, loader=default_loader(NAME), config_dir=REPO / "configs")
    with TestClient(app, raise_server_exceptions=False) as client:
        assert app.state.holder.wait(60)
        yield client


def test_model_api_with_faulty_versions(registry_uri: str, source: str, tmp_path: Path) -> None:
    failing = faults.register_faulty_version(kind="failing", from_version=int(source))
    slow = faults.register_faulty_version(kind="slow", from_version=int(source), delay_ms=50)
    body = {"trips": [TRIP, dict(TRIP, trip_distance=6.0)]}
    with _client_for(registry_uri, int(source), tmp_path) as base:
        expected = base.post("/v1/predict", json=body).json()["predictions"]
    with _client_for(registry_uri, failing["version"], tmp_path) as bad:
        assert bad.get("/ready").status_code == 200
        started = time.perf_counter()
        response = bad.post("/v1/predict", json=body)
        assert response.status_code == 500
        assert time.perf_counter() - started < 5
        metrics = bad.get("/metrics").text
        counted = [
            line
            for line in metrics.splitlines()
            if line.startswith("model_api_http_requests_total")
            and 'endpoint="/v1/predict"' in line
            and 'status="500"' in line
        ]
        assert counted
        assert float(counted[0].split()[-1]) == 1.0
        assert 'model_api_prediction_errors_total{stage="model"} 1.0' in metrics
    with _client_for(registry_uri, slow["version"], tmp_path) as late:
        assert late.get("/ready").status_code == 200
        got = late.post("/v1/predict", json=body).json()["predictions"]
    assert [p["duration_min"] for p in got] == [p["duration_min"] for p in expected]


def test_cli_register_list_remove(
    registry_uri: str, source: str, capsys: pytest.CaptureFixture[str]
) -> None:
    from harness.__main__ import main

    assert main(["faults", "register", "--kind", "failing", "--from-version", source]) == 0
    created = json.loads(capsys.readouterr().out)
    assert created["kind"] == "failing"
    assert created["alias_set"] is False
    assert main(["faults", "list"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["version"] == created["version"]
    assert main(["faults", "remove", "--version", source]) == 1
    assert main(["faults", "remove", "--version", str(created["version"])]) == 0


def test_stored_model_names_no_host_path(registry_uri: str, source: str, tmp_path: Path) -> None:
    """The version is logged like the framework's own model (a pickled instance), so nothing in
    it points at a file of the registering host (a Windows path breaks a Linux pod)."""
    failing = faults.register_faulty_version(kind="failing", from_version=int(source))
    local = Path(
        mlflow.artifacts.download_artifacts(
            artifact_uri=f"models:/{NAME}/{failing['version']}", dst_path=str(tmp_path)
        )
    )
    mlmodel = (local / "MLmodel").read_text(encoding="utf-8")
    assert "model_code_path" not in mlmodel
    assert "python_model.pkl" in mlmodel
    assert str(REPO) not in mlmodel
    assert str(REPO).replace("\\", "/") not in mlmodel
    assert "harness" not in mlmodel
    for key in faults.ARTEFACT_KEYS:
        assert key in mlmodel
