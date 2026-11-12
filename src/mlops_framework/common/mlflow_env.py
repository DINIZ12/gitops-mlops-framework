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


def prepare_mlflow_client_env() -> None:
    """Turn off presigned multipart downloads unless the user has set the variable."""
    os.environ.setdefault(PROXY_MULTIPART_DOWNLOAD_ENV, "false")
