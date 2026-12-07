"""Tests of the MLflow client environment helper."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from mlops_framework.common.mlflow_env import (
    PROXY_MULTIPART_DOWNLOAD_ENV,
    SUPPRESS_URL_PRINTING_ENV,
    prepare_mlflow_client_env,
    run_url,
)


def test_suppresses_view_run_lines_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SUPPRESS_URL_PRINTING_ENV, "x")
    monkeypatch.delenv(SUPPRESS_URL_PRINTING_ENV)  # tracked, so it is absent again afterwards
    prepare_mlflow_client_env()
    assert os.environ[SUPPRESS_URL_PRINTING_ENV] == "true"


def test_an_explicit_value_for_the_view_run_lines_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SUPPRESS_URL_PRINTING_ENV, "false")
    prepare_mlflow_client_env()
    assert os.environ[SUPPRESS_URL_PRINTING_ENV] == "false"


def test_run_url_only_for_http_servers() -> None:
    assert (
        run_url("http://mlflow:5000/", "2", "abc") == "http://mlflow:5000/#/experiments/2/runs/abc"
    )
    assert run_url("https://m.example", "1", "r") == "https://m.example/#/experiments/1/runs/r"
    assert run_url("sqlite:///mlruns/mlflow.db", "1", "r") is None
    assert run_url("file:///tmp/mlruns", "1", "r") is None


def test_sets_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROXY_MULTIPART_DOWNLOAD_ENV, raising=False)
    prepare_mlflow_client_env()
    assert os.environ[PROXY_MULTIPART_DOWNLOAD_ENV] == "false"


def test_keeps_a_user_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(PROXY_MULTIPART_DOWNLOAD_ENV, "true")
    prepare_mlflow_client_env()
    assert os.environ[PROXY_MULTIPART_DOWNLOAD_ENV] == "true"


def test_module_does_not_import_mlflow() -> None:
    code = (
        "import sys, mlops_framework.common.mlflow_env; "
        "sys.exit(1 if 'mlflow' in sys.modules else 0)"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
