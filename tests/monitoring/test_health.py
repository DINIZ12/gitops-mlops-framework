"""``mlops monitoring health``: model API readiness and version against the champion."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
from prometheus_client import generate_latest
from typer.testing import CliRunner

from mlops_framework.cli import app
from mlops_framework.common.config import load_monitoring_config
from mlops_framework.monitoring import health

NOW = datetime(2026, 12, 8, 12, 0, tzinfo=UTC)
URL = "http://model-api.test:8000"


def fake_fetch(answers: dict[str, Any]) -> Any:
    """``fetch`` answering per path: ``(status, body)`` or an exception to raise."""
    calls: list[tuple[str, float]] = []

    def fetch(url: str, timeout: float) -> tuple[int, Any]:
        calls.append((url, timeout))
        answer = answers[url.rsplit("/", 1)[1]]
        if isinstance(answer, BaseException):
            raise answer
        return answer

    fetch.calls = calls  # type: ignore[attr-defined]
    return fetch


READY = (200, {"status": "ready", "model": {"name": "nyc-green-duration", "version": "3"}})
VERSION = (200, {"model": {"version": "3", "state": "ready"}})


@pytest.mark.parametrize(
    ("answers", "champion", "status", "ready", "served"),
    [
        ({"ready": READY, "version": VERSION}, "3", "ok", True, "3"),
        ({"ready": READY, "version": VERSION}, "2", "version_mismatch", True, "3"),
        ({"ready": READY, "version": VERSION}, None, "no_champion", True, "3"),
        (
            {"ready": (503, {"status": "loading"}), "version": (200, {"model": {"version": "3"}})},
            "3",
            "not_ready",
            False,
            "3",
        ),
        ({"ready": OSError("connection refused")}, "3", "unreachable", False, None),
        ({"ready": TimeoutError("timed out")}, None, "unreachable", False, None),
    ],
)
def test_statuses(
    answers: dict[str, Any], champion: str | None, status: str, ready: bool, served: str | None
) -> None:
    fetch = fake_fetch(answers)
    doc = health.check_health(URL + "/", champion, timeout=2.5, fetch=fetch, now=NOW)
    assert (doc["status"], doc["ready"], doc["served_version"]) == (status, ready, served)
    assert doc["champion_version"] == champion
    assert doc["model_api_url"] == URL
    assert all(timeout == 2.5 for _, timeout in fetch.calls)
    assert doc["checked_at"] == NOW.isoformat()


def test_version_endpoint_failure_keeps_ready_answer() -> None:
    doc = health.check_health(
        URL,
        "3",
        timeout=1,
        fetch=fake_fetch({"ready": READY, "version": OSError("reset")}),
        now=NOW,
    )
    assert doc["status"] == "ok"
    assert doc["served_version"] == "3"
    assert doc["error"].startswith("/version: OSError")


def test_gauges() -> None:
    doc = health.check_health(
        URL, "2", timeout=1, fetch=fake_fetch({"ready": READY, "version": VERSION}), now=NOW
    )
    text = generate_latest(health.health_registry(doc)).decode()
    assert "mlops_service_ready 1.0" in text
    assert "mlops_service_health_ok 0.0" in text
    assert 'mlops_service_health_status{status="version_mismatch"} 1.0' in text
    assert 'mlops_service_health_status{status="ok"} 0.0' in text
    assert "mlops_service_served_version 3.0" in text
    assert "mlops_service_champion_version 2.0" in text
    down = health.check_health(URL, None, timeout=1, fetch=fake_fetch({"ready": OSError()}))
    text = generate_latest(health.health_registry(down)).decode()
    assert "mlops_service_served_version" not in text
    assert "mlops_service_champion_version" not in text


def test_model_api_url_from_config_and_environment(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_monitoring_config(config_dir)
    assert cfg.health.model_api_url == "http://model-api.serving.svc.cluster.local:8000"
    assert cfg.health.timeout_seconds == 5
    monkeypatch.setenv("MLOPS_MODEL_API_URL", "http://127.0.0.1:18000")
    assert load_monitoring_config(config_dir).health.model_api_url == "http://127.0.0.1:18000"
    assert load_monitoring_config(config_dir, apply_env=False).health.model_api_url.startswith(
        "http://model-api.serving"
    )
    monkeypatch.setenv("MLOPS_MODEL_API_URL", "model-api:8000")
    with pytest.raises(ValueError, match="model_api_url"):
        load_monitoring_config(config_dir)


# --------------------------------------------------------------------------- real HTTP
class _Handler(BaseHTTPRequestHandler):
    answers: ClassVar[dict[str, tuple[int, Any]]] = {}

    def do_GET(self) -> None:
        status, body = self.answers.get(self.path, (404, {"detail": "not found"}))
        raw = json.dumps(body).encode() if body is not None else b"not json"
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args: Any) -> None:
        pass


@pytest.fixture
def api_server() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_http_get_json(api_server: str) -> None:
    _Handler.answers = {"/ready": (503, {"status": "failed"}), "/x": (200, None)}
    assert health.http_get_json(f"{api_server}/ready", 2) == (503, {"status": "failed"})
    assert health.http_get_json(f"{api_server}/x", 2) == (200, None)
    with pytest.raises(OSError, match=r".+"):
        health.http_get_json("http://127.0.0.1:1/ready", 2)


def test_command_with_champion_and_failed_push(
    mlflow_env: dict[str, str], api_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _Handler.answers = {"/ready": READY, "/version": VERSION}
    monkeypatch.setenv("MLOPS_MODEL_API_URL", api_server)
    monkeypatch.setenv("MLOPS_PUSHGATEWAY_URL", "http://127.0.0.1:1")
    monkeypatch.setattr(
        "mlops_framework.monitoring.runs.champion_version",
        lambda settings: SimpleNamespace(version=3),
    )
    result = CliRunner().invoke(app, ["monitoring", "health"])
    assert result.exit_code == 0, result.output
    doc = json.loads(result.stdout)
    assert doc["status"] == "ok"
    assert doc["champion_version"] == "3"
    assert doc["pushgateway"]["pushed"] is False
    assert doc["pushgateway"]["job"] == "mlops_monitoring_health"
    assert doc["warnings"]
    assert doc["warnings"][0].startswith("Pushgateway push failed")


def test_command_unreachable_without_champion(
    mlflow_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLOPS_MODEL_API_URL", "http://127.0.0.1:1")
    result = CliRunner().invoke(app, ["monitoring", "health"])
    assert result.exit_code == 0, result.output
    doc = json.loads(result.stdout)
    assert (doc["status"], doc["champion_version"], doc["ready"]) == ("unreachable", None, False)
    assert doc["warnings"] == []  # no Pushgateway configured: nothing pushed, no warning
    assert doc["pushgateway"]["pushed"] is False
