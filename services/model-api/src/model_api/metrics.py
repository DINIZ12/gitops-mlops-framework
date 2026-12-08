"""Prometheus metrics of the service (one registry per app instance).

Latency buckets are dense around the 100 ms p95 target of PR1 so that
``histogram_quantile(0.95, ...)`` is precise where it matters. Each app owns its own
:class:`~prometheus_client.CollectorRegistry`; with several uvicorn worker processes every
worker exposes its own series, so the deployment scales with pod replicas and one worker per
pod (see README).
"""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    disable_created_metrics,
    generate_latest,
)

# The ``*_created`` timestamp series double the exposition size and are unused by Prometheus.
disable_created_metrics()

LATENCY_BUCKETS: tuple[float, ...] = (
    0.005,
    0.01,
    0.02,
    0.03,
    0.05,
    0.075,
    0.1,
    0.125,
    0.15,
    0.2,
    0.3,
    0.5,
    1.0,
    2.5,
    5.0,
)
BATCH_BUCKETS: tuple[float, ...] = (1, 2, 5, 10, 20, 50, 100)
PREFIX = "model_api"


class Metrics:
    """All metrics of one app instance."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry(auto_describe=True)
        r = self.registry
        self.requests = Counter(
            f"{PREFIX}_http_requests",
            "HTTP requests by route template, method and status code.",
            ["endpoint", "method", "status"],
            registry=r,
        )
        self.latency = Histogram(
            f"{PREFIX}_http_request_duration_seconds",
            "HTTP request latency in seconds (server side, full request).",
            ["endpoint", "method"],
            buckets=LATENCY_BUCKETS,
            registry=r,
        )
        self.in_flight = Gauge(
            f"{PREFIX}_http_requests_in_flight",
            "HTTP requests currently being processed.",
            registry=r,
        )
        self.predictions = Counter(
            f"{PREFIX}_predictions", "Trips predicted (one per trip, not per request).", registry=r
        )
        self.clipped = Counter(
            f"{PREFIX}_predictions_clipped",
            "Predictions clipped to the configured range, by side (low/high).",
            ["side"],
            registry=r,
        )
        self.batch_size = Histogram(
            f"{PREFIX}_batch_size",
            "Trips per accepted prediction request.",
            buckets=BATCH_BUCKETS,
            registry=r,
        )
        self.errors = Counter(
            f"{PREFIX}_prediction_errors",
            "Prediction requests that failed by stage "
            "(validation, not_ready, features, model, internal).",
            ["stage"],
            registry=r,
        )
        self.prediction_log_dropped = Counter(
            f"{PREFIX}_prediction_log_dropped",
            "Prediction-log records dropped because the log queue was full or the sink failed.",
            registry=r,
        )
        self.prediction_log_written = Counter(
            f"{PREFIX}_prediction_log_written",
            "Prediction-log records written to the sink (s3: uploaded), by sink.",
            ["sink"],
            registry=r,
        )
        self.prediction_log_objects = Counter(
            f"{PREFIX}_prediction_log_objects",
            "Prediction-log objects uploaded to the object store.",
            registry=r,
        )
        self.prediction_log_upload_failures = Counter(
            f"{PREFIX}_prediction_log_upload_failures",
            "Failed upload attempts of prediction-log objects.",
            registry=r,
        )
        self.prediction_log_pending = Gauge(
            f"{PREFIX}_prediction_log_pending",
            "Prediction-log records buffered and not yet uploaded.",
            registry=r,
        )
        self.prediction_log_last_flush = Gauge(
            f"{PREFIX}_prediction_log_last_flush_timestamp_seconds",
            "Unix time of the last successful prediction-log write.",
            registry=r,
        )
        self.model_info = Gauge(
            f"{PREFIX}_model_info",
            "Served model (value 1 for the loaded model).",
            ["model_name", "model_version", "source"],
            registry=r,
        )
        self.model_loaded = Gauge(
            f"{PREFIX}_model_loaded", "1 when a model is loaded and /ready is 200.", registry=r
        )
        for stage in ("validation", "not_ready", "features", "model", "internal"):
            self.errors.labels(stage=stage)
        for side in ("low", "high"):
            self.clipped.labels(side=side)

    def set_model(self, name: str, version: str, source: str) -> None:
        """Record the loaded model."""
        self.model_info.labels(model_name=name, model_version=version, source=source).set(1)
        self.model_loaded.set(1)

    def render(self) -> tuple[bytes, str]:
        """Exposition text and its content type."""
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
