"""Offline checks of the platform files: Compose limits/ports, footprint parsing, smoke helpers."""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
COMPOSE = REPO / "compose" / "docker-compose.yaml"
BUCKETS = {
    "raw",
    "validated",
    "quarantine",
    "features",
    "reference",
    "mlflow-artifacts",
    "dvc-store",
}


def _load_script(name: str) -> ModuleType:
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_platform_{name}", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def compose() -> dict:
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def footprint() -> ModuleType:
    return _load_script("measure_footprint")


@pytest.fixture(scope="module")
def smoke() -> ModuleType:
    return _load_script("platform_smoke")


# --------------------------------------------------------------------------- compose
def test_compose_project_name_and_services(compose: dict) -> None:
    assert compose["name"] == "mlops"
    expected = {
        "postgres",
        "seaweedfs",
        "create-buckets",
        "mlflow",
        "airflow-init",
        "airflow-apiserver",
        "airflow-scheduler",
        "airflow-dag-processor",
        "airflow-triggerer",
        "trainer",
        "model-api",
    }
    assert set(compose["services"]) == expected


def test_every_service_has_limits_and_restart_policy(compose: dict) -> None:
    for name, svc in compose["services"].items():
        limits = svc["deploy"]["resources"]["limits"]
        assert limits["memory"], name
        assert float(limits["cpus"]) > 0, name
        assert "restart" in svc, name


def test_ports_are_published_on_loopback_only(compose: dict) -> None:
    published = [p for svc in compose["services"].values() for p in svc.get("ports", [])]
    assert published
    for port in published:
        assert port.startswith(("127.0.0.1:", "[::1]:")), port


def test_long_running_memory_limits_fit_the_budget(compose: dict) -> None:
    def mib(text: str) -> float:
        value, unit = float(text[:-1]), text[-1].upper()
        return value * {"M": 1, "G": 1024}[unit]

    one_shot = {"create-buckets", "airflow-init"}
    total = sum(
        mib(svc["deploy"]["resources"]["limits"]["memory"])
        for name, svc in compose["services"].items()
        if name not in one_shot
    )
    assert total <= 12 * 1024


def test_bucket_job_creates_all_buckets(compose: dict) -> None:
    env = compose["services"]["create-buckets"]["environment"]
    assert set(env["MLOPS_BUCKETS"].split(",")) == BUCKETS


def test_mlflow_serves_artifacts_from_the_bucket(compose: dict) -> None:
    command = compose["services"]["mlflow"]["command"]
    assert "--serve-artifacts" in command
    assert "--artifacts-destination=s3://mlflow-artifacts" in command
    hosts = next(c for c in command if c.startswith("--allowed-hosts="))
    assert "mlflow:*" in hosts
    assert "localhost:*" in hosts


def test_airflow_s3_connection_is_valid_json(compose: dict) -> None:
    env = compose["services"]["airflow-scheduler"]["environment"]
    assert env["AIRFLOW__CORE__EXECUTOR"] == "LocalExecutor"
    conn = json.loads(env["AIRFLOW_CONN_MLOPS_S3"])
    assert conn["conn_type"] == "aws"
    assert conn["extra"]["endpoint_url"] == "http://seaweedfs:8333"


def test_smoke_dag_is_valid_python_without_pipeline_imports() -> None:
    tree = ast.parse((REPO / "dags" / "platform_smoke.py").read_text(encoding="utf-8"))
    imported = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import | ast.ImportFrom)
        for alias in (node.names if isinstance(node, ast.Import) else [ast.alias(node.module)])
    }
    assert "mlops_framework" not in imported
    assert imported <= {"__future__", "os", "pendulum", "airflow", "requests"}


# --------------------------------------------------------------------------- measure_footprint
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0B", 0),
        ("512KiB", 512 * 1024),
        ("123.5MiB", 123.5 * 1024**2),
        ("1GiB", 1024**3),
        ("1.5GB", 1.5e9),
        ("20kB", 20_000),
    ],
)
def test_parse_size(footprint: ModuleType, text: str, expected: float) -> None:
    assert footprint.parse_size(text) == pytest.approx(expected)


def test_parse_size_rejects_garbage(footprint: ModuleType) -> None:
    with pytest.raises(ValueError, match="unrecognised"):
        footprint.parse_size("12 parsecs")


def test_parse_percent(footprint: ModuleType) -> None:
    assert footprint.parse_percent("12.34%") == pytest.approx(12.34)
    assert footprint.parse_percent("--") == 0.0


def test_summarise_per_container_and_totals(footprint: ModuleType) -> None:
    lines = [
        (0.0, '{"Name":"a","MemUsage":"100MiB / 1GiB","CPUPerc":"10.00%"}'),
        (0.0, '{"Name":"b","MemUsage":"50MiB / 512MiB","CPUPerc":"1.00%"}'),
        (5.0, '{"Name":"a","MemUsage":"200MiB / 1GiB","CPUPerc":"30.00%"}'),
        (5.0, '{"Name":"b2","MemUsage":"0B / 512MiB","CPUPerc":"0.00%"}'),
    ]
    samples = [footprint.parse_stats_line(line, t) for t, line in lines]
    summary = footprint.summarise(samples, {"a": "svc-a", "b": "svc-b", "b2": "svc-b"})
    a = summary["containers"]["a"]
    assert a == {
        "service": "svc-a",
        "samples": 2,
        "mem_mean_mib": 150.0,
        "mem_peak_mib": 200.0,
        "mem_limit_mib": 1024.0,
        "cpu_mean_pct": 20.0,
        "cpu_peak_pct": 30.0,
    }
    totals = summary["totals"]
    assert totals["sample_rounds"] == 2
    assert totals["mem_peak_mib"] == 200.0  # round 0: 150, round 1: 200
    assert totals["mem_mean_mib"] == 175.0
    assert totals["mem_limit_sum_mib"] == 1536.0
    assert totals["cpu_peak_pct"] == 30.0

    report = {
        "label": "t",
        "started_at": "now",
        "settings": {"duration_s": 5, "interval_s": 5},
        "summary": summary,
    }
    table = footprint.to_markdown(report)
    assert "| a | svc-a | 2 | 150.0 | 200.0 | 1024.0 | 20.0 | 30.0 |" in table
    assert "**total**" in table


# --------------------------------------------------------------------------- platform_smoke
def test_read_env_file(smoke: ModuleType, tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("# c\n\nS3_ACCESS_KEY_ID=key\nS3_SECRET_ACCESS_KEY='s=x'\nBROKEN\n")
    assert smoke.read_env_file(env) == {"S3_ACCESS_KEY_ID": "key", "S3_SECRET_ACCESS_KEY": "s=x"}
    assert smoke.read_env_file(tmp_path / "missing") == {}


def test_resolve_settings_precedence(smoke: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "MLFLOW_TRACKING_URI",
        "MLOPS_S3_ENDPOINT_URL",
        "MLOPS_S3_REGION",
        "MLOPS_S3_ACCESS_KEY_ID",
        "MLOPS_S3_SECRET_ACCESS_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    args = argparse.Namespace(mlflow_uri=None, s3_endpoint=None)
    env = {"S3_HOST_PORT": "9000", "S3_ACCESS_KEY_ID": "file-key", "S3_SECRET_ACCESS_KEY": "s"}
    cfg = smoke.resolve_settings(args, env)
    assert cfg["s3_endpoint"] == "http://localhost:9000"
    assert cfg["mlflow_uri"] == "http://localhost:5000"
    assert cfg["key"] == "file-key"
    monkeypatch.setenv("MLOPS_S3_ACCESS_KEY_ID", "env-key")
    args = argparse.Namespace(mlflow_uri="http://m:1", s3_endpoint=None)
    cfg = smoke.resolve_settings(args, env)
    assert cfg["key"] == "env-key"
    assert cfg["mlflow_uri"] == "http://m:1"
