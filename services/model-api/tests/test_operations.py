"""Operational endpoints: /health, /ready, /version, /metrics, OpenAPI and model start-up."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient

from model_api.model import (
    DummyDurationModel,
    LoadedModel,
    ModelConfigError,
    ModelState,
    model_uri,
)
from model_api.settings import ServiceSettings, redact_uri, scrub


def wait_until(predicate: Callable[[], bool], timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and not predicate():
        time.sleep(0.01)
    return predicate()


def _metric(text: str, line_start: str) -> float:
    for line in text.splitlines():
        if line.startswith(line_start + " "):
            return float(line.rsplit(" ", 1)[1])
    raise AssertionError(f"metric {line_start!r} not found")


def test_health_is_ok(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ready_before_and_after_load(client_factory: Callable[..., Any]) -> None:
    release = threading.Event()

    def slow_loader(settings: ServiceSettings) -> LoadedModel:
        release.wait(10)
        return LoadedModel(
            predictor=DummyDurationModel(), name="slow", version="3", source="dummy", uri="x"
        )

    with client_factory(slow_loader, wait_ready=False) as c:
        before = c.get("/ready")
        assert before.status_code == 503
        assert before.json()["status"] == "loading"
        assert c.get("/health").status_code == 200  # liveness never waits for the model
        predict = c.post(
            "/v1/predict",
            json={
                "trips": [
                    {
                        "pickup_datetime": "2026-08-12T11:15:00",
                        "PULocationID": 1,
                        "DOLocationID": 2,
                        "trip_distance": 1.0,
                        "VendorID": 1,
                    }
                ]
            },
        )
        assert predict.status_code == 503
        assert predict.json()["detail"] == "model not ready (state: loading)"
        assert _metric(c.get("/metrics").text, "model_api_model_loaded") == 0.0
        release.set()
        assert c.app.state.holder.wait(10)  # type: ignore[attr-defined]
        after = c.get("/ready")
        assert after.status_code == 200
        assert after.json() == {
            "status": "ready",
            "model": {"name": "slow", "version": "3"},
            "detail": None,
        }
        assert _metric(c.get("/metrics").text, "model_api_model_loaded") == 1.0


def test_failing_load_is_retried_and_reported(
    client_factory: Callable[..., Any], capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[int] = []

    def failing_loader(settings: ServiceSettings) -> LoadedModel:
        calls.append(1)
        raise ConnectionError("tracking server http://user:s3cret@mlflow:5000 unreachable")

    with client_factory(failing_loader, model_load_attempts=3, model_load_backoff_s=0.01) as c:
        holder = c.app.state.holder  # type: ignore[attr-defined]
        assert wait_until(lambda: len(calls) >= 5)  # it keeps trying past MODEL_LOAD_ATTEMPTS
        ready = c.get("/ready")
        assert ready.status_code == 503
        body = ready.json()
        assert body["status"] == "retrying"
        assert body["attempts"] >= 3
        assert "ConnectionError" in body["detail"]
        assert "s3cret" not in body["detail"]
        assert c.get("/health").status_code == 200
        assert c.get("/version").json()["model"]["state"] == "retrying"
        assert holder.state is ModelState.RETRYING
    err = capsys.readouterr().err
    assert "model load still failing, retrying" in err
    assert "MODEL NOT LOADED" not in err
    assert "s3cret" not in err


def test_load_recovers_after_more_failures_than_the_attempt_budget(
    client_factory: Callable[..., Any],
) -> None:
    attempts_budget = 2
    calls: list[int] = []
    go = threading.Event()

    def recovering(settings: ServiceSettings) -> LoadedModel:
        calls.append(1)
        if len(calls) <= attempts_budget + 2:
            raise OSError("registry not reachable yet")
        go.wait(10)
        return LoadedModel(
            predictor=DummyDurationModel(), name="m", version="1", source="dummy", uri="x"
        )

    with client_factory(
        recovering, wait_ready=False, model_load_attempts=attempts_budget, model_load_backoff_s=0.0
    ) as c:
        holder = c.app.state.holder  # type: ignore[attr-defined]
        assert wait_until(lambda: len(calls) == attempts_budget + 3)  # blocked in the 5th call
        assert c.get("/ready").json()["status"] == "retrying"
        go.set()
        assert wait_until(lambda: holder.ready)
        ready = c.get("/ready")
        assert ready.status_code == 200
        assert ready.json()["model"] == {"name": "m", "version": "1"}
        assert holder.attempts == attempts_budget + 3


def test_configuration_error_is_final(
    client_factory: Callable[..., Any], capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[int] = []

    def misconfigured(settings: ServiceSettings) -> LoadedModel:
        calls.append(1)
        raise ModelConfigError("MODEL_VERSION must be a registered version number")

    with client_factory(misconfigured, model_load_attempts=2, model_load_backoff_s=0.01) as c:
        time.sleep(0.1)  # a retry, if there were one, would happen within this time
        ready = c.get("/ready")
        assert ready.status_code == 503
        assert ready.json()["status"] == "failed"
    assert len(calls) == 1
    assert "MODEL NOT LOADED" in capsys.readouterr().err


def test_shutdown_during_retry_does_not_hang(client_factory: Callable[..., Any]) -> None:
    def failing(settings: ServiceSettings) -> LoadedModel:
        raise OSError("down")

    started = time.monotonic()
    with client_factory(failing, model_load_attempts=1, model_load_backoff_s=60.0) as c:
        holder = c.app.state.holder  # type: ignore[attr-defined]
        assert holder.state is ModelState.RETRYING  # now sleeping in its 60 s backoff
        thread = holder._thread
    assert thread is not None
    assert not thread.is_alive()
    assert time.monotonic() - started < 4.0


def test_load_succeeds_after_transient_failures(client_factory: Callable[..., Any]) -> None:
    calls: list[int] = []

    def flaky(settings: ServiceSettings) -> LoadedModel:
        calls.append(1)
        if len(calls) < 3:
            raise OSError("not yet")
        return LoadedModel(
            predictor=DummyDurationModel(), name="m", version="1", source="dummy", uri="x"
        )

    with client_factory(flaky, model_load_attempts=5) as c:
        assert c.get("/ready").status_code == 200
        assert c.app.state.holder.attempts == 3  # type: ignore[attr-defined]


@pytest.mark.parametrize("version", [None, "champion", "latest", "@champion", "0", "1.2"])
def test_mlflow_source_requires_numeric_version(
    client_factory: Callable[..., Any], version: str | None
) -> None:
    with client_factory(model_source="mlflow", model_version=version, model_load_attempts=5) as c:
        holder = c.app.state.holder  # type: ignore[attr-defined]
        assert holder.state is ModelState.FAILED
        assert holder.attempts == 1  # configuration errors are not retried
        assert "MODEL_VERSION" in c.get("/ready").json()["detail"]


def test_model_uri_pins_one_version() -> None:
    assert model_uri("nyc-green-duration", "12") == "models:/nyc-green-duration/12"
    with pytest.raises(ModelConfigError):
        model_uri("nyc-green-duration", "champion")


def test_redaction_helpers() -> None:
    assert redact_uri("http://u:p@host:5000/x") == "http://***@host:5000/x"
    assert redact_uri("http://host:5000") == "http://host:5000"
    assert scrub("see https://a:b@h/ and s3://k@bucket") == "see https://***@h/ and s3://***@bucket"
    # a password that contains '@': nothing of it may remain
    assert scrub("API request to http://user:p@ss@mlflow:5000/api failed") == (
        "API request to http://***@mlflow:5000/api failed"
    )


def test_version(client_factory: Callable[..., Any]) -> None:
    with client_factory(git_commit="abc1234", build_date="2026-11-12", image_tag="0.3.1") as c:
        body = c.get("/version").json()
    assert body["service"] == "model-api"
    assert body["service_version"] == "0.3.1"
    assert body["api_version"] == "v1"
    assert body["model"]["name"] == "dummy-duration"
    assert body["model"]["version"] == "1"
    assert body["model"]["source"] == "dummy"
    assert body["model"]["state"] == "ready"
    assert body["build"] == {
        "git_commit": "abc1234",
        "build_date": "2026-11-12",
        "image_tag": "0.3.1",
    }
    assert body["clip"] == {"min_minutes": 1.0, "max_minutes": 60.0}


def test_metrics_counters_move(client: TestClient, trip: dict[str, Any]) -> None:
    client.post("/v1/predict", json={"trips": [trip, dict(trip, trip_distance=0.1)]})
    client.post("/v1/predict", json={"trips": [dict(trip, trip_distance=50.0)]})
    client.post("/v1/predict", json={"trips": [dict(trip, PULocationID=0)]})
    text = client.get("/metrics").text
    assert client.get("/metrics").headers["content-type"].startswith("text/plain")
    ok = 'model_api_http_requests_total{endpoint="/v1/predict",method="POST",status="200"}'
    bad = 'model_api_http_requests_total{endpoint="/v1/predict",method="POST",status="422"}'
    assert _metric(text, ok) == 2.0
    assert _metric(text, bad) == 1.0
    assert _metric(text, "model_api_predictions_total") == 3.0
    assert _metric(text, 'model_api_predictions_clipped_total{side="low"}') == 1.0
    assert _metric(text, 'model_api_predictions_clipped_total{side="high"}') == 1.0
    assert _metric(text, 'model_api_prediction_errors_total{stage="validation"}') == 1.0
    assert _metric(text, "model_api_batch_size_count") == 2.0
    latency = 'model_api_http_request_duration_seconds_bucket{endpoint="/v1/predict",le="0.1",'
    assert latency + 'method="POST"}' in text
    info = 'model_api_model_info{model_name="dummy-duration",model_version="1",source="dummy"}'
    assert _metric(text, info) == 1.0
    # the scrape itself is in flight while the exposition is rendered
    assert _metric(text, "model_api_http_requests_in_flight") == 1.0


def test_unmatched_route_has_bounded_label(client: TestClient) -> None:
    assert client.get("/does/not/exist/123").status_code == 404
    text = client.get("/metrics").text
    assert 'endpoint="unmatched",method="GET",status="404"' in text
    assert "/does/not/exist" not in text


def test_openapi_document(client: TestClient) -> None:
    spec = client.get("/openapi.json").json()
    paths = spec["paths"]
    assert set(paths) >= {"/v1/predict", "/health", "/ready", "/version", "/metrics"}
    predict = paths["/v1/predict"]["post"]
    assert set(predict["responses"]) == {"200", "422", "500", "503"}
    ok_schema = predict["responses"]["200"]["content"]["application/json"]["schema"]
    assert ok_schema["$ref"].endswith("/PredictResponse")
    assert set(paths["/ready"]["get"]["responses"]) == {"200", "503"}
    assert "text/plain" in paths["/metrics"]["get"]["responses"]["200"]["content"]
    schemas = spec["components"]["schemas"]
    trip = schemas["Trip"]
    assert trip["additionalProperties"] is False
    assert set(trip["required"]) == {
        "pickup_datetime",
        "PULocationID",
        "DOLocationID",
        "trip_distance",
        "VendorID",
    }
    assert trip["properties"]["PULocationID"]["maximum"] == 265
    assert trip["properties"]["trip_distance"]["exclusiveMinimum"] == 0
    assert schemas["PredictRequest"]["properties"]["trips"]["maxItems"] == 100


def test_stop_line_reports_dropped_next_to_written(
    client_factory: Callable[..., Any], capsys: pytest.CaptureFixture[str]
) -> None:
    with client_factory() as c:
        assert c.get("/health").status_code == 200
    lines = [
        json.loads(line)
        for line in capsys.readouterr().err.splitlines()
        if "model API stopped" in line
    ]
    assert len(lines) == 1
    assert lines[0]["prediction_log_written"] == 0
    assert lines[0]["prediction_log_dropped"] == 0
