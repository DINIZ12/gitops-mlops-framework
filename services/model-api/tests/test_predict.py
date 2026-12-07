"""POST /v1/predict: happy paths, validation rules, clipping, request ids, prediction log."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mlops_framework.features import MODEL_INPUTS_A, build_serving_frame
from model_api.app import create_app
from model_api.model import DummyDurationModel, LoadedModel

URL = "/v1/predict"
CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs"


def dummy_minutes(trip: dict[str, Any]) -> float:
    """What the dummy model predicts for one trip (raw, unclipped)."""
    frame = build_serving_frame([trip])
    return float(DummyDurationModel().predict(frame)[0])


def test_single_trip(client: TestClient, trip: dict[str, Any]) -> None:
    response = client.post(URL, json={"trips": [trip]})
    assert response.status_code == 200
    body = response.json()
    assert body["model"] == {"name": "dummy-duration", "version": "1"}
    assert body["request_id"] == response.headers["x-request-id"]
    assert len(body["predictions"]) == 1
    # off-peak midday: 4 * 2.5 - 1 = 9.0
    assert body["predictions"][0] == {"duration_min": pytest.approx(9.0), "clipped": False}
    assert body["predictions"][0]["duration_min"] == pytest.approx(dummy_minutes(trip))


def test_batch_of_100_keeps_order(client: TestClient, trip: dict[str, Any]) -> None:
    trips = [dict(trip, trip_distance=1.0 + i * 0.1) for i in range(100)]
    response = client.post(URL, json={"trips": trips})
    assert response.status_code == 200
    got = [p["duration_min"] for p in response.json()["predictions"]]
    assert len(got) == 100
    assert got == pytest.approx([min(4.0 * (1.0 + i * 0.1) - 1.0, 60.0) for i in range(100)])


@pytest.mark.parametrize("n", [0, 101])
def test_batch_size_limits(client: TestClient, trip: dict[str, Any], n: int) -> None:
    response = client.post(URL, json={"trips": [trip] * n})
    assert response.status_code == 422
    error = response.json()["detail"][0]
    assert error["loc"] == ["body", "trips"]
    assert error["type"] == ("too_short" if n == 0 else "too_long")


@pytest.mark.parametrize(
    ("field", "value", "error_type"),
    [
        ("PULocationID", 0, "greater_than_equal"),
        ("PULocationID", 266, "less_than_equal"),
        ("DOLocationID", 0, "greater_than_equal"),
        ("DOLocationID", 266, "less_than_equal"),
        ("PULocationID", "74", "int_type"),
        ("PULocationID", 7.5, "int_type"),
        ("PULocationID", True, "int_type"),
        ("trip_distance", 0, "greater_than"),
        ("trip_distance", -1.2, "greater_than"),
        ("trip_distance", 100.01, "less_than_equal"),
        ("trip_distance", "2.5", "float_type"),
        ("VendorID", 0, "greater_than_equal"),
        ("VendorID", None, "int_type"),
        ("passenger_count", -1, "greater_than_equal"),
        ("passenger_count", 10, "less_than_equal"),
        ("RatecodeID", 0, "greater_than_equal"),
        ("trip_type", 3, "less_than_equal"),
        ("pickup_datetime", "yesterday", "value_error"),
        ("pickup_datetime", "2012-12-31T23:59:00", "value_error"),
        ("pickup_datetime", 1786696200, "value_error"),
        ("pickup_datetime", 1786696200.5, "value_error"),
        ("pickup_datetime", "1786696200", "value_error"),
        ("pickup_datetime", "2026-08-12", "value_error"),
        ("pickup_datetime", True, "value_error"),
        ("pickup_datetime", None, "value_error"),
    ],
)
def test_validation_rules(
    client: TestClient, trip: dict[str, Any], field: str, value: Any, error_type: str
) -> None:
    response = client.post(URL, json={"trips": [dict(trip, **{field: value})]})
    assert response.status_code == 422, response.text
    errors = response.json()["detail"]
    assert [e["loc"] for e in errors] == [["body", "trips", 0, field]]
    assert errors[0]["type"] == error_type


@pytest.mark.parametrize("field", ["pickup_datetime", "PULocationID", "trip_distance", "VendorID"])
def test_required_fields(client: TestClient, trip: dict[str, Any], field: str) -> None:
    incomplete = {k: v for k, v in trip.items() if k != field}
    response = client.post(URL, json={"trips": [incomplete]})
    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "missing"


def test_trip_distance_at_max_is_accepted(client: TestClient, trip: dict[str, Any]) -> None:
    response = client.post(URL, json={"trips": [dict(trip, trip_distance=100.0)]})
    assert response.status_code == 200


def test_optional_fields_null_or_set(client: TestClient, trip: dict[str, Any]) -> None:
    nulls = dict(trip, passenger_count=None, RatecodeID=None, trip_type=None)
    full = dict(trip, passenger_count=1, RatecodeID=1, trip_type=2)
    response = client.post(URL, json={"trips": [nulls, full, trip]})
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 3


@pytest.mark.parametrize("where", ["trip", "body"])
def test_unknown_field_rejected(client: TestClient, trip: dict[str, Any], where: str) -> None:
    body: dict[str, Any] = {"trips": [dict(trip, fare_amount=12.5)]}
    if where == "body":
        body = {"trips": [trip], "model_version": "2"}
    response = client.post(URL, json=body)
    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "extra_forbidden"


def test_malformed_json_is_422(client: TestClient) -> None:
    response = client.post(URL, content=b"{not json", headers={"content-type": "application/json"})
    assert response.status_code == 422


def test_clipping_at_both_ends(client: TestClient, trip: dict[str, Any]) -> None:
    short = dict(trip, trip_distance=0.1)  # raw 4 * 0.1 - 1 = -0.6
    long = dict(trip, trip_distance=40.0)  # raw 159
    response = client.post(URL, json={"trips": [short, trip, long]})
    preds = response.json()["predictions"]
    assert preds[0] == {"duration_min": 1.0, "clipped": True}
    assert preds[1]["clipped"] is False
    assert preds[2] == {"duration_min": 60.0, "clipped": True}


def test_timezone_offset_converted_to_new_york(client: TestClient, trip: dict[str, Any]) -> None:
    # 12:15 UTC in August = 08:15 EDT = morning peak -> +3 minutes in the dummy model
    local = client.post(URL, json={"trips": [dict(trip, pickup_datetime="2026-08-12T08:15:00")]})
    utc = client.post(URL, json={"trips": [dict(trip, pickup_datetime="2026-08-12T12:15:00Z")]})
    assert utc.json()["predictions"] == local.json()["predictions"]
    assert local.json()["predictions"][0]["duration_min"] == pytest.approx(12.0)


def test_request_id_is_honoured(client: TestClient, trip: dict[str, Any]) -> None:
    response = client.post(URL, json={"trips": [trip]}, headers={"X-Request-ID": "req-42.a:b"})
    assert response.headers["x-request-id"] == "req-42.a:b"
    assert response.json()["request_id"] == "req-42.a:b"


@pytest.mark.parametrize("header", [None, "bad id with spaces", "x" * 129])
def test_request_id_generated_when_absent_or_invalid(
    client: TestClient, trip: dict[str, Any], header: str | None
) -> None:
    headers = {"X-Request-ID": header} if header is not None else {}
    response = client.post(URL, json={"trips": [trip]}, headers=headers)
    rid = response.headers["x-request-id"]
    assert rid != header
    assert len(rid) == 32
    assert response.json()["request_id"] == rid


def test_request_id_on_error_and_ops_responses(client: TestClient) -> None:
    assert client.post(URL, json={"trips": []}).headers["x-request-id"]
    assert client.get("/health", headers={"X-Request-ID": "h1"}).headers["x-request-id"] == "h1"


def test_prediction_log_content(
    client_factory: Callable[..., Any],
    trip: dict[str, Any],
    log_path: Path,
    prediction_log_reader: Callable[[Path], list[dict[str, Any]]],
) -> None:
    trips = [dict(trip, trip_distance=0.1, passenger_count=None), dict(trip, RatecodeID=1)]
    with client_factory() as c:
        c.post(URL, json={"trips": trips}, headers={"X-Request-ID": "log-test"})
    records = prediction_log_reader(log_path)
    assert len(records) == 2
    first, second = records
    assert first["request_id"] == second["request_id"] == "log-test"
    assert [first["trip_index"], second["trip_index"]] == [0, 1]
    assert first["inputs"] == {
        "pickup_datetime": "2026-08-12T11:15:00",
        "PULocationID": 74,
        "DOLocationID": 236,
        "trip_distance": 0.1,
        "VendorID": 2,
        "passenger_count": None,
        "RatecodeID": None,
        "trip_type": None,
    }
    assert first["prediction_raw"] == pytest.approx(-0.6)
    assert first["prediction"] == 1.0
    assert first["clipped"] is True
    assert second["inputs"]["RatecodeID"] == 1
    assert second["prediction"] == second["prediction_raw"] == pytest.approx(9.0)
    assert first["model_name"] == "dummy-duration"
    assert first["model_version"] == "1"
    ts = pd.Timestamp(first["ts"])
    assert ts.tz is not None
    assert ts.utcoffset() == pd.Timedelta(0)


def test_prediction_log_failure_does_not_fail_request(
    client: TestClient, trip: dict[str, Any]
) -> None:
    pred_log = client.app.state.prediction_log  # type: ignore[attr-defined]

    def broken(records: Any) -> None:
        raise OSError("disk full")

    pred_log._queue.put_nowait = broken  # simulate a sink that cannot accept records
    pred_log._queue.maxsize = 1
    response = client.post(URL, json={"trips": [trip]})
    assert response.status_code == 200


def test_prediction_log_full_queue_drops_and_counts(
    client_factory: Callable[..., Any], trip: dict[str, Any]
) -> None:
    with client_factory(prediction_log_queue_size=1) as c:
        pred_log = c.app.state.prediction_log  # type: ignore[attr-defined]
        pred_log.close()  # writer stopped: the queue can no longer drain
        pred_log._queue.put_nowait({"filler": True})
        response = c.post(URL, json={"trips": [trip, trip, trip]})
        assert response.status_code == 200
        assert pred_log.dropped == 3
        assert "model_api_prediction_log_dropped_total 3.0" in c.get("/metrics").text


class _ModelReturning:
    def __init__(self, values: Any) -> None:
        self.values = values
        self.frames: list[pd.DataFrame] = []

    def predict(self, data: pd.DataFrame) -> Any:
        self.frames.append(data)
        return self.values


def _loader_for(predictor: Any) -> Callable[..., LoadedModel]:
    return lambda settings: LoadedModel(
        predictor=predictor, name="stub", version="7", source="dummy", uri="stub"
    )


def test_model_receives_exactly_the_model_inputs(
    client_factory: Callable[..., Any], trip: dict[str, Any]
) -> None:
    stub = _ModelReturning(pd.Series([5.0, 6.0]))
    with client_factory(_loader_for(stub)) as c:
        response = c.post(URL, json={"trips": [trip, dict(trip, passenger_count=0)]})
    assert response.status_code == 200
    assert response.json()["model"] == {"name": "stub", "version": "7"}
    frame = stub.frames[0]
    assert tuple(frame.columns) == MODEL_INPUTS_A
    pd.testing.assert_frame_equal(
        frame, build_serving_frame([trip, dict(trip, passenger_count=0)]), check_like=False
    )


@pytest.mark.parametrize("values", [np.array([1.0, 2.0]), np.array([np.nan]), "boom"])
def test_bad_model_output_is_500(
    client_factory: Callable[..., Any], trip: dict[str, Any], values: Any
) -> None:
    stub = _ModelReturning(values)
    with client_factory(_loader_for(stub)) as c:
        response = c.post(URL, json={"trips": [trip]}, headers={"X-Request-ID": "e500"})
        metrics = c.get("/metrics").text
    assert response.status_code == 500
    assert response.json() == {"detail": "model prediction failed", "request_id": "e500"}
    assert 'model_api_prediction_errors_total{stage="model"} 1.0' in metrics


@pytest.mark.parametrize("value", ["0001-01-01T00:00:00Z", "9999-12-31T23:59:59-12:00"])
def test_pickup_near_datetime_limits_is_422(
    client: TestClient, trip: dict[str, Any], value: str
) -> None:
    response = client.post(URL, json={"trips": [dict(trip, pickup_datetime=value)]})
    assert response.status_code == 422, response.text
    assert response.json()["detail"][0]["loc"] == ["body", "trips", 0, "pickup_datetime"]


def test_unexpected_exception_is_a_500_in_the_error_schema(
    make_settings: Callable[..., Any],
    trip: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def boom(**_: Any) -> None:
        raise RuntimeError("kaboom")

    monkeypatch.setattr("model_api.app.PredictResponse", boom)  # outside the guarded stages
    app = create_app(make_settings(), config_dir=CONFIG_DIR)
    with TestClient(app, raise_server_exceptions=False) as c:
        assert app.state.holder.wait(10)
        response = c.post(URL, json={"trips": [trip]}, headers={"X-Request-ID": "boom-1"})
        metrics = c.get("/metrics").text
    assert response.status_code == 500
    assert response.json() == {"detail": "internal server error", "request_id": "boom-1"}
    assert response.headers["x-request-id"] == "boom-1"
    assert 'model_api_prediction_errors_total{stage="internal"} 1.0' in metrics
    ok = 'model_api_http_requests_total{endpoint="/v1/predict",method="POST",status="500"} 1.0'
    assert ok in metrics
    err = capsys.readouterr().err
    assert err.count("unexpected error") == 1
    assert "RuntimeError" in err


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity", "1e999"])
@pytest.mark.parametrize("where", ["trip_distance", "PULocationID", "unknown_field"])
def test_non_finite_numbers_in_the_body_are_422(
    client: TestClient, literal: str, where: str
) -> None:
    trip = {
        "pickup_datetime": "2026-08-12T11:15:00",
        "PULocationID": 74,
        "DOLocationID": 236,
        "trip_distance": 2.5,
        "VendorID": 2,
    }
    trip[where] = "@@"
    raw = '{"trips": [' + json.dumps(trip).replace('"@@"', literal) + "]}"
    response = client.post(
        URL,
        content=raw.encode(),
        headers={"content-type": "application/json", "X-Request-ID": "nan-1"},
    )
    assert response.status_code == 422, response.text
    assert response.headers["x-request-id"] == "nan-1"
    errors = response.json()["detail"]
    assert errors
    for e in errors:
        assert set(e) == {"loc", "msg", "type"}


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2026-08-12T11:15:00", "2026-08-12T11:15:00"),
        ("2026-08-12 11:15:00", "2026-08-12T11:15:00"),
        ("2026-08-12T11:15", "2026-08-12T11:15:00"),
        ("2026-08-12 11:15", "2026-08-12T11:15:00"),
        ("2026-08-12T11:15:00.250", "2026-08-12T11:15:00.250000"),
        ("2026-08-12T15:15:00Z", "2026-08-12T11:15:00"),
        ("2026-08-12T17:15:00+02:00", "2026-08-12T11:15:00"),
        ("2026-08-12T17:15:00+0200", "2026-08-12T11:15:00"),
        ("2026-08-12T11:15:00-04:00", "2026-08-12T11:15:00"),
    ],
)
def test_documented_pickup_forms_stay_valid(
    make_settings: Callable[..., Any],
    log_path: Path,
    prediction_log_reader: Callable[[Path], list[dict[str, Any]]],
    trip: dict[str, Any],
    value: str,
    expected: str,
) -> None:
    app = create_app(make_settings(), config_dir=CONFIG_DIR)
    with TestClient(app) as c:
        assert app.state.holder.wait(10)
        response = c.post(URL, json={"trips": [dict(trip, pickup_datetime=value)]})
        assert response.status_code == 200, response.text
    assert prediction_log_reader(log_path)[0]["inputs"]["pickup_datetime"] == expected
