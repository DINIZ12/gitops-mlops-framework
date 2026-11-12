"""Tests of the MLflow client environment helper."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from mlops_framework.common.mlflow_env import (
    PROXY_MULTIPART_DOWNLOAD_ENV,
    prepare_mlflow_client_env,
)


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
