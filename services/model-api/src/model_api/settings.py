"""Service settings from the environment (pydantic-settings) plus ``configs/serving.yaml``.

Environment variables (no prefix, case-insensitive):

* ``MODEL_SOURCE`` -- ``mlflow`` (default) or ``dummy``;
* ``MODEL_NAME`` -- registered model name (default: ``model.name`` of ``serving.yaml``);
* ``MODEL_VERSION`` -- the registered version number to serve (digits only; aliases such as
  ``champion`` or ``latest`` are refused, so a deployment always pins one version);
* ``MLFLOW_TRACKING_URI`` -- tracking/registry server (also read by MLflow itself);
* ``MODEL_LOAD_ATTEMPTS`` -- consecutive load failures after which the state is ``retrying``
  (temporary errors are retried without limit); ``MODEL_LOAD_BACKOFF_S`` /
  ``MODEL_LOAD_BACKOFF_MAX_S`` -- first and maximum backoff between attempts;
* ``PREDICTION_LOG_SINK`` (``stdout``, ``file`` or ``s3``) / ``PREDICTION_LOG_PATH`` --
  override ``prediction_log`` of the YAML;
* ``PREDICTION_LOG_S3_BUCKET``, ``..._S3_PREFIX``, ``PREDICTION_LOG_FLUSH_SECONDS`` and
  ``..._FLUSH_RECORDS`` -- override ``prediction_log.s3`` of the YAML;
  ``PREDICTION_LOG_S3_ENDPOINT_URL``, ``..._S3_REGION``, ``..._MAX_PENDING_RECORDS`` and
  ``PREDICTION_LOG_WRITER_ID`` -- the ``s3`` sink (credentials: ``AWS_ACCESS_KEY_ID`` and
  ``AWS_SECRET_ACCESS_KEY``, read by boto3 only);
* ``LOG_LEVEL`` / ``LOG_FORMAT`` (``json`` or ``text``);
* ``GIT_COMMIT``, ``BUILD_DATE``, ``IMAGE_TAG`` -- build information shown by ``/version``.

The YAML is read from ``$MLOPS_CONFIG_DIR`` (see :mod:`mlops_framework.common.config`).
"""

from __future__ import annotations

import re
import socket
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit, urlunsplit

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from mlops_framework.common.config import ServingConfig, load_serving_config
from model_api.prediction_log import S3Settings


class ServiceSettings(BaseSettings):
    """Runtime settings of the model API."""

    model_config = SettingsConfigDict(extra="ignore", case_sensitive=False)

    model_source: Literal["mlflow", "dummy"] = "mlflow"
    model_name: str | None = None
    model_version: str | None = None
    mlflow_tracking_uri: str | None = None
    model_load_attempts: int = Field(default=5, ge=1)
    model_load_backoff_s: float = Field(default=2.0, ge=0)
    model_load_backoff_max_s: float = Field(default=30.0, ge=0)

    prediction_log_sink: Literal["stdout", "file", "s3"] | None = None
    prediction_log_path: str | None = None
    prediction_log_queue_size: int = Field(default=10_000, ge=1)
    prediction_log_s3_bucket: str | None = None
    prediction_log_s3_prefix: str | None = None
    prediction_log_s3_endpoint_url: str | None = None
    prediction_log_s3_region: str = "us-east-1"
    prediction_log_flush_seconds: float | None = Field(default=None, gt=0)
    prediction_log_flush_records: int | None = Field(default=None, ge=1)
    prediction_log_max_pending_records: int = Field(default=50_000, ge=1)
    prediction_log_writer_id: str | None = None

    log_level: str = "INFO"
    log_format: Literal["json", "text"] = "json"

    git_commit: str = "unknown"
    build_date: str = "unknown"
    image_tag: str = "unknown"

    def s3_settings(self, cfg: ServingConfig) -> S3Settings:
        """Settings of the ``s3`` sink: the YAML values, overridden by the environment.

        The writer id defaults to the host name, which is the pod name in the cluster.
        """
        y = cfg.prediction_log.s3
        return S3Settings(
            bucket=self.prediction_log_s3_bucket or y.bucket,
            prefix=y.prefix
            if self.prediction_log_s3_prefix is None
            else self.prediction_log_s3_prefix,
            endpoint_url=self.prediction_log_s3_endpoint_url or None,
            region=self.prediction_log_s3_region,
            flush_seconds=self.prediction_log_flush_seconds or y.flush_seconds,
            flush_records=self.prediction_log_flush_records or y.flush_records,
            max_pending_records=self.prediction_log_max_pending_records,
            writer_id=self.prediction_log_writer_id or socket.gethostname(),
        )

    def serving_config(self, directory: Path | None = None) -> ServingConfig:
        """``serving.yaml`` with the prediction-log overrides of the environment applied.

        The merged document is validated again, so a sink or a path that the model does not
        accept is an error at start-up.
        """
        cfg = load_serving_config(directory)
        updates: dict[str, str] = {}
        if self.prediction_log_sink is not None:
            updates["sink"] = self.prediction_log_sink
        if self.prediction_log_path is not None:
            updates["path"] = self.prediction_log_path
        if not updates:
            return cfg
        data = cfg.model_dump()
        data["prediction_log"].update(updates)
        return ServingConfig.model_validate(data)


_USERINFO_RE = re.compile(r"//[^/\s]*@")


def scrub(text: str) -> str:
    """Remove URL user-info anywhere in ``text``, up to the last ``@`` of the authority."""
    return _USERINFO_RE.sub("//***@", text)


def redact_uri(uri: str | None) -> str | None:
    """``uri`` without user-info (``http://user:secret@host`` -> ``http://***@host``)."""
    if not uri:
        return uri
    parts = urlsplit(uri)
    if "@" not in parts.netloc:
        return uri
    host = parts.netloc.rsplit("@", 1)[1]
    return urlunsplit(parts._replace(netloc=f"***@{host}"))
