"""FastAPI application of the trip-duration model API (report SR2.6, Section 5.5, FR8).

Pipeline of ``POST /v1/predict``: Pydantic validation -> shared feature library
(:func:`mlops_framework.features.build_serving_frame`) -> ``model.predict`` (raw minutes)
-> clip to the configured range -> response, plus one prediction-log line per trip.

Concurrency. Inference is CPU-bound (pandas feature construction and LightGBM), so the
prediction endpoint is a plain ``def``: FastAPI runs it in the AnyIO worker threadpool and
the event loop stays free for ``/health``, ``/ready`` and ``/metrics`` while a batch is being
scored. An ``async def`` endpoint would run the CPU work on the event loop and stall every
other request, including the probes. LightGBM releases the GIL inside its C++ prediction
code; throughput beyond one core comes from more pod replicas (or uvicorn workers).

Run with ``uvicorn --factory model_api.app:create_app``.
"""

# No ``from __future__ import annotations`` here: FastAPI must resolve the endpoint
# annotations, which refer to request models built inside :func:`create_app`.

import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, MutableMapping
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from fastapi import FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, Response

from mlops_framework.features import FEATURE_SET_VERSION, build_serving_frame
from model_api import __version__
from model_api.logging_setup import get_logger, setup_logging
from model_api.metrics import Metrics
from model_api.model import Loader, ModelHolder, default_loader
from model_api.prediction_log import PredictionLogger, SinkHooks
from model_api.schemas import (
    BuildInfo,
    ErrorResponse,
    HealthResponse,
    ModelInfo,
    ModelRef,
    Prediction,
    PredictResponse,
    ReadyResponse,
    VersionResponse,
    build_request_models,
    trip_record,
)
from model_api.settings import ServiceSettings

API_VERSION = "v1"
REQUEST_ID_HEADER = "X-Request-ID"
TRAFFIC_CLASS_HEADER = "X-Traffic-Class"
SHUTDOWN_FLUSH_SECONDS = 12.0  # within uvicorn's --timeout-graceful-shutdown 20
_REQUEST_ID_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._:-")
_QUIET_PATHS = frozenset({"/health", "/ready", "/metrics"})

log = get_logger("model_api.app")
access_log = get_logger("model_api.access")

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


class ServiceError(Exception):
    """An error answered with :class:`ErrorResponse` and the given status code."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def valid_request_id(value: str | None) -> bool:
    """Accept caller ids of 1-128 characters from ``[A-Za-z0-9._:-]``."""
    return bool(value) and len(value) <= 128 and set(value) <= _REQUEST_ID_CHARS


class RequestContextMiddleware:
    """Request id (honoured or generated), in-flight gauge, request metrics, access log."""

    def __init__(self, app: ASGIApp, metrics: Metrics) -> None:
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        incoming = None
        for key, value in scope.get("headers", []):
            if key == b"x-request-id":
                incoming = value.decode("latin-1")
                break
        request_id = incoming if valid_request_id(incoming) else uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        status = 500
        started = time.perf_counter()

        async def send_with_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = list(message.get("headers", []))
                headers.append((b"x-request-id", request_id.encode("latin-1")))
                message["headers"] = headers
            await send(message)

        self.metrics.in_flight.inc()
        try:
            await self.app(scope, receive, send_with_id)
        finally:
            self.metrics.in_flight.dec()
            elapsed = time.perf_counter() - started
            route = scope.get("route")
            endpoint = getattr(route, "path", None) or "unmatched"
            method = scope.get("method", "")
            self.metrics.requests.labels(endpoint=endpoint, method=method, status=str(status)).inc()
            self.metrics.latency.labels(endpoint=endpoint, method=method).observe(elapsed)
            level = 10 if scope.get("path") in _QUIET_PATHS else 20
            access_log.log(
                level,
                "request",
                extra={
                    "request_id": request_id,
                    "method": method,
                    "path": scope.get("path"),
                    "status": status,
                    "duration_ms": round(elapsed * 1000, 3),
                },
            )


def create_app(
    settings: ServiceSettings | None = None,
    *,
    loader: Loader | None = None,
    config_dir: Path | None = None,
) -> FastAPI:
    """Build the app; the model is loaded in the background when the lifespan starts."""
    settings = settings or ServiceSettings()
    setup_logging(settings.log_level, settings.log_format)
    cfg = settings.serving_config(config_dir)
    clip_lo, clip_hi = cfg.clip.min_minutes, cfg.clip.max_minutes
    trip_model, request_model = build_request_models(cfg.request)

    metrics = Metrics()
    holder = ModelHolder(settings, loader or default_loader(cfg.model.name), cfg.model.name)
    holder.on_loaded = lambda m: metrics.set_model(m.name, m.version, m.source)
    sink = cfg.prediction_log.sink
    prediction_log = PredictionLogger(
        sink,
        cfg.prediction_log.path,
        queue_size=settings.prediction_log_queue_size,
        hooks=SinkHooks(
            on_drop=metrics.prediction_log_dropped.inc,
            on_written=metrics.prediction_log_written.labels(sink=sink).inc,
            on_object=metrics.prediction_log_objects.inc,
            on_upload_failure=metrics.prediction_log_upload_failures.inc,
            on_pending=metrics.prediction_log_pending.set,
            on_flush=metrics.prediction_log_last_flush.set,
        ),
        s3=settings.s3_settings(cfg),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        log.info(
            "starting model API",
            extra={
                "service_version": __version__,
                "model_source": settings.model_source,
                "prediction_log_sink": prediction_log.sink,
                "git_commit": settings.git_commit,
            },
        )
        prediction_log.start()
        holder.start()
        try:
            yield
        finally:
            holder.stop()
            prediction_log.close(SHUTDOWN_FLUSH_SECONDS if sink == "s3" else 5.0)
            log.info(
                "model API stopped",
                extra={
                    "prediction_log_written": prediction_log.written,
                    "prediction_log_dropped": prediction_log.dropped,
                },
            )

    app = FastAPI(
        title="NYC green-taxi trip-duration API",
        version=__version__,
        description=(
            "Predicts the duration (minutes) of NYC green-taxi trips at their start. "
            f"Predictions are clipped to [{clip_lo:g}, {clip_hi:g}] minutes. "
            "Every response carries an `X-Request-ID` header (the caller's, if valid)."
        ),
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.serving_config = cfg
    app.state.metrics = metrics
    app.state.holder = holder
    app.state.prediction_log = prediction_log
    app.state.trip_model = trip_model
    app.add_middleware(RequestContextMiddleware, metrics=metrics)

    @app.exception_handler(ServiceError)
    async def _service_error(request: Request, exc: ServiceError) -> JSONResponse:
        body = ErrorResponse(detail=exc.detail, request_id=request.state.request_id)
        return JSONResponse(body.model_dump(), status_code=exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> Response:
        metrics.errors.labels(stage="validation").inc()
        # FastAPI's default handler echoes ``input`` and ``ctx``: a body with NaN, Infinity
        # or 1e999 then cannot be serialised (500), and ``ctx`` can hold exception objects.
        # Clients need only where, what and which rule.
        errors = [
            {"loc": list(e["loc"]), "msg": str(e["msg"]), "type": str(e["type"])}
            for e in exc.errors()
        ]
        return JSONResponse({"detail": errors}, status_code=422)

    @app.exception_handler(Exception)
    async def _unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        # Runs in Starlette's outermost middleware, outside RequestContextMiddleware: the
        # header is set here, and the request counter keeps its default status 500.
        request_id: str = request.state.request_id
        metrics.errors.labels(stage="internal").inc()
        log.error(
            "unexpected error",
            extra={"request_id": request_id, "path": request.url.path},
            exc_info=exc,
        )
        body = ErrorResponse(detail="internal server error", request_id=request_id)
        return JSONResponse(
            body.model_dump(), status_code=500, headers={REQUEST_ID_HEADER: request_id}
        )

    error_responses: dict[int | str, dict[str, Any]] = {
        500: {"model": ErrorResponse, "description": "Feature construction or model failed."},
        503: {"model": ErrorResponse, "description": "The model is not loaded yet."},
    }

    @app.post(
        f"/{API_VERSION}/predict",
        response_model=PredictResponse,
        responses=error_responses,
        tags=["prediction"],
        summary="Predict trip durations for 1-100 trips",
    )
    def predict(
        body: request_model,  # type: ignore[valid-type]
        request: Request,
        x_traffic_class: Annotated[
            str | None,
            Header(
                alias=TRAFFIC_CLASS_HEADER,
                pattern=r"(?i)^(live|warmup)$",
                description=(
                    "Traffic class of the request, case-insensitive: `live` (default when "
                    "absent) or `warmup` (synthetic requests of a release check). It is "
                    "recorded in the prediction log. Any other value is rejected with 422."
                ),
            ),
        ] = None,
    ) -> PredictResponse:
        """Validate, build features, predict raw minutes, clip, log and respond."""
        request_id: str = request.state.request_id
        traffic_class = (x_traffic_class or "live").lower()
        if not holder.ready or holder.model is None:
            metrics.errors.labels(stage="not_ready").inc()
            raise ServiceError(503, f"model not ready (state: {holder.state.value})")
        model = holder.model
        trips = body.trips  # type: ignore[attr-defined]
        try:
            frame = build_serving_frame([t.model_dump() for t in trips])
        except Exception as exc:
            metrics.errors.labels(stage="features").inc()
            log.exception("feature construction failed", extra={"request_id": request_id})
            raise ServiceError(500, "feature construction failed") from exc
        try:
            raw = np.asarray(model.predictor.predict(frame), dtype="float64").reshape(-1)
            if raw.shape[0] != len(trips) or not np.isfinite(raw).all():
                raise ValueError(f"model returned {raw.shape[0]} values for {len(trips)} trips")
        except Exception as exc:
            metrics.errors.labels(stage="model").inc()
            log.exception("model prediction failed", extra={"request_id": request_id})
            raise ServiceError(500, "model prediction failed") from exc

        clipped_values = np.clip(raw, clip_lo, clip_hi)
        low, high = raw < clip_lo, raw > clip_hi
        metrics.predictions.inc(len(trips))
        metrics.batch_size.observe(len(trips))
        if low.any():
            metrics.clipped.labels(side="low").inc(int(low.sum()))
        if high.any():
            metrics.clipped.labels(side="high").inc(int(high.sum()))

        now = datetime.now(UTC).isoformat()
        prediction_log.log(
            {
                "ts": now,
                "request_id": request_id,
                "trip_index": i,
                "inputs": trip_record(trip),
                "prediction_raw": float(raw[i]),
                "prediction": float(clipped_values[i]),
                "clipped": bool(low[i] or high[i]),
                "model_name": model.name,
                "model_version": model.version,
                "traffic_class": traffic_class,
                "writer_id": prediction_log.writer_id,
            }
            for i, trip in enumerate(trips)
        )
        return PredictResponse(
            predictions=[
                Prediction(duration_min=float(v), clipped=bool(lo or hi))
                for v, lo, hi in zip(clipped_values, low, high, strict=True)
            ],
            model=ModelRef(name=model.name, version=model.version),
            request_id=request_id,
        )

    @app.get("/health", response_model=HealthResponse, tags=["operations"])
    async def health() -> HealthResponse:
        """Liveness: the process answers. Never touches the model."""
        return HealthResponse()

    @app.get(
        "/ready",
        response_model=ReadyResponse,
        responses={
            503: {"model": ReadyResponse, "description": "Model loading, retrying or failed."}
        },
        tags=["operations"],
    )
    async def ready() -> Response:
        """Readiness: 200 only when the model is loaded."""
        model = holder.model
        if holder.ready and model is not None:
            body = ReadyResponse(
                status="ready", model=ModelRef(name=model.name, version=model.version)
            )
            return JSONResponse(body.model_dump(exclude={"attempts"}))
        body = ReadyResponse(
            status=holder.state.value, detail=holder.error, attempts=holder.attempts
        )
        return JSONResponse(body.model_dump(), status_code=503)

    @app.get("/version", response_model=VersionResponse, tags=["operations"])
    async def version() -> VersionResponse:
        """Service, model and build information."""
        model = holder.model
        info = ModelInfo(
            name=model.name if model else (settings.model_name or cfg.model.name),
            version=model.version if model else settings.model_version,
            source=model.source if model else settings.model_source,
            uri=model.uri if model else None,
            run_id=model.run_id if model else None,
            loaded_at=model.loaded_at if model else None,
            state=holder.state.value,
        )
        return VersionResponse(
            service="model-api",
            service_version=__version__,
            api_version=API_VERSION,
            feature_set_version=FEATURE_SET_VERSION,
            model=info,
            build=BuildInfo(
                git_commit=settings.git_commit,
                build_date=settings.build_date,
                image_tag=settings.image_tag,
            ),
            clip={"min_minutes": clip_lo, "max_minutes": clip_hi},
        )

    @app.get(
        "/metrics",
        response_class=PlainTextResponse,
        responses={200: {"content": {"text/plain": {}}, "description": "Prometheus text."}},
        tags=["operations"],
    )
    async def prometheus_metrics() -> Response:
        """Prometheus metrics in the text exposition format."""
        payload, content_type = metrics.render()
        return Response(content=payload, media_type=content_type)

    return app
