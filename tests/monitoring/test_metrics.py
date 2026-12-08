"""Pushgateway payloads (fake push function, no network)."""

from __future__ import annotations

from typing import Any

from prometheus_client import generate_latest

from mlops_framework.monitoring import metrics

DRIFT = {
    "generated_at": "2026-12-08T06:00:00+00:00",
    "window": {"rows": 1234},
    "significant_drift": True,
    "features": [
        {"name": "trip_distance", "score": 0.25, "drifted": True},
        {"name": "VendorID", "score": 0.01, "drifted": False},
        {"name": "passenger_count", "score": None, "drifted": False},
    ],
}
PERFORMANCE = {
    "generated_at": "2026-12-08T06:00:00+00:00",
    "champion_mae": 2.9,
    "reference_mae": 2.6,
    "ratio": 2.9 / 2.6,
    "performance_condition": True,
    "online": {"mae": None, "matched": 0},
}


class FakePush:
    def __init__(self, fail: bool = False) -> None:
        self.calls: list[tuple[str, str, bytes]] = []
        self.fail = fail

    def __call__(self, url: str, *, job: str, registry: Any) -> None:
        if self.fail:
            raise OSError("connection refused")
        self.calls.append((url, job, generate_latest(registry)))


def test_drift_payload() -> None:
    push = FakePush()
    result = metrics.push(
        "http://gw:9091", metrics.DRIFT_JOB, metrics.drift_registry(DRIFT), push_fn=push
    )
    assert result == {"pushed": True, "job": "mlops_monitoring_drift", "reason": None}
    url, job, payload = push.calls[0]
    text = payload.decode()
    assert (url, job) == ("http://gw:9091", "mlops_monitoring_drift")
    assert 'mlops_drift_score{feature="trip_distance"} 0.25' in text
    assert 'mlops_drift_score{feature="passenger_count"}' not in text
    assert 'mlops_drift_feature_drifted{feature="trip_distance"} 1.0' in text
    assert 'mlops_drift_feature_drifted{feature="passenger_count"} 0.0' in text
    assert "mlops_drift_significant 1.0" in text
    assert "mlops_drift_window_rows 1234.0" in text
    assert "mlops_drift_last_run_timestamp_seconds 1.7967096e+09" in text


def test_performance_payload_leaves_out_missing_values() -> None:
    push = FakePush()
    metrics.push(
        "http://gw:9091",
        metrics.PERFORMANCE_JOB,
        metrics.performance_registry(PERFORMANCE),
        push_fn=push,
    )
    _, job, payload = push.calls[0]
    text = payload.decode()
    assert job == "mlops_monitoring_performance"
    for name in (
        "mlops_performance_champion_mae 2.9",
        "mlops_performance_reference_mae 2.6",
        "mlops_performance_ratio",
        "mlops_performance_condition 1.0",
        "mlops_online_matched_rows 0.0",
        "mlops_performance_last_run_timestamp_seconds",
    ):
        assert name in text
    assert "mlops_online_mae " not in text


def test_failed_or_unconfigured_push_does_not_raise() -> None:
    registry = metrics.drift_registry(DRIFT)
    failed = metrics.push("http://gw:9091", metrics.DRIFT_JOB, registry, push_fn=FakePush(True))
    assert failed["pushed"] is False
    assert "connection refused" in failed["reason"]
    unset = metrics.push(None, metrics.DRIFT_JOB, registry, push_fn=FakePush())
    assert unset == {
        "pushed": False,
        "job": "mlops_monitoring_drift",
        "reason": "no Pushgateway URL configured",
    }
