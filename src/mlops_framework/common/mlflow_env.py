"""Environment for MLflow clients, set once before the first MLflow call.

The local MLflow 3.17 server proxies artefacts to an S3 store (SeaweedFS). MLflow 3.17
clients then download artefacts through presigned S3 URLs that name the in-network host
(``http://seaweedfs:8333/...``). A client outside that network cannot resolve this host, so
downloads hang in retries. ``MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD=false`` makes the client
use the plain proxied download through the tracking server instead.

This module does not import mlflow, so it is cheap to call before mlflow is imported.
"""

from __future__ import annotations

import os

PROXY_MULTIPART_DOWNLOAD_ENV = "MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD"
#: MLflow prints "View run" lines to stdout at the end of a run on an HTTP server. The CLI
#: commands print a JSON result on stdout, so the lines are off; :func:`run_url` feeds the log.
SUPPRESS_URL_PRINTING_ENV = "MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT"


def prepare_mlflow_client_env() -> None:
    """Set the client defaults; a value already in the environment always wins.

    Presigned multipart downloads are turned off, and MLflow's "View run" lines on stdout are
    suppressed so that stdout carries only the JSON result of a command.
    """
    os.environ.setdefault(PROXY_MULTIPART_DOWNLOAD_ENV, "false")
    os.environ.setdefault(SUPPRESS_URL_PRINTING_ENV, "true")


def run_url(tracking_uri: str, experiment_id: str, run_id: str) -> str | None:
    """URL of a run in the MLflow UI, or ``None`` when the tracking URI is not an HTTP(S) server."""
    if not tracking_uri.startswith(("http://", "https://")):
        return None
    return f"{tracking_uri.rstrip('/')}/#/experiments/{experiment_id}/runs/{run_id}"
