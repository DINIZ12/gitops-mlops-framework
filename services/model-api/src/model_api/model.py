"""Model loading: one pinned MLflow registry version or the built-in dummy model.

The service depends only on the ``mlflow.pyfunc`` interface: ``predict(frame)`` takes the
14 variant (a) model-input columns produced by
:func:`mlops_framework.features.build_serving_frame` and returns raw minutes.

Start-up policy. The model is loaded in a background thread started by the app lifespan, so
the process serves ``/health`` immediately while ``/ready`` answers 503. Transient failures
(e.g. the tracking server is still starting in Compose, or the version is not registered
yet) are retried without limit, with exponential backoff (``MODEL_LOAD_BACKOFF_S``, default
2 s, doubling, capped at ``MODEL_LOAD_BACKOFF_MAX_S``, default 30 s). ``/ready`` stays 503 and
shows the state, the number of attempts and the scrubbed last error. After
``MODEL_LOAD_ATTEMPTS`` (default 5) consecutive failures the state changes from ``loading``
to ``retrying`` and each further failure logs a warning. Configuration errors (no or
non-numeric ``MODEL_VERSION``) are final: no retry, state ``failed``. Either way the process
stays alive, so the readiness probe keeps the pod out of the Service and a rollout stalls
visibly instead of crash-looping. The loader thread stops at shutdown (the backoff wait is
interrupted). The MLflow client retries every HTTP call itself (by default 7 times with
exponential backoff and a 120 s timeout, about 4 minutes per attempt); the image lowers this
with ``MLFLOW_HTTP_REQUEST_MAX_RETRIES`` / ``_BACKOFF_FACTOR`` / ``_TIMEOUT`` so that the
retry policy above stays the one that matters.
"""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Protocol

import numpy as np
import pandas as pd

from mlops_framework.common.mlflow_env import prepare_mlflow_client_env
from mlops_framework.features import MODEL_INPUTS_A
from model_api.logging_setup import get_logger
from model_api.settings import ServiceSettings, redact_uri, scrub

log = get_logger(__name__)

_VERSION_RE = re.compile(r"^[1-9][0-9]*$")
DUMMY_MODEL_NAME = "dummy-duration"
DUMMY_MODEL_VERSION = "1"


class Predictor(Protocol):
    """What the service needs from a model (``mlflow.pyfunc.PyFuncModel`` satisfies it)."""

    def predict(self, data: pd.DataFrame) -> Any:
        """Raw predicted minutes for every row of ``data``."""


class ModelConfigError(ValueError):
    """The model cannot be loaded because of the configuration; retrying cannot help."""


@dataclass(frozen=True)
class LoadedModel:
    """A loaded model and the metadata reported by ``/version`` and the responses."""

    predictor: Predictor
    name: str
    version: str
    source: str
    uri: str
    run_id: str | None = None
    loaded_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


class DummyDurationModel:
    """Deterministic stand-in with the production model's interface.

    ``minutes = 4 * trip_distance - 1 + 3 * peak``, where ``peak`` is 1 in the morning and
    evening peak hour bands. Monotone in distance; below 1 minute for distances under 0.5
    miles off-peak and above 60 minutes beyond about 15 miles, so clipping is exercised.
    """

    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """Raw minutes for a frame with exactly the :data:`MODEL_INPUTS_A` columns."""
        if tuple(data.columns) != MODEL_INPUTS_A:
            raise ValueError(f"expected columns {list(MODEL_INPUTS_A)}, got {list(data.columns)}")
        distance = data["trip_distance"].to_numpy(dtype="float64")
        peak = data["hour_band"].isin(["morning_peak", "evening_peak"]).to_numpy(dtype="float64")
        return 4.0 * distance - 1.0 + 3.0 * peak


def load_dummy(settings: ServiceSettings) -> LoadedModel:
    """The built-in dummy model."""
    return LoadedModel(
        predictor=DummyDurationModel(),
        name=DUMMY_MODEL_NAME,
        version=DUMMY_MODEL_VERSION,
        source="dummy",
        uri="builtin:dummy",
    )


def model_uri(name: str, version: str | None) -> str:
    """``models:/<name>/<version>`` for one pinned numeric version (aliases are refused)."""
    if not version or not _VERSION_RE.match(version):
        raise ModelConfigError(
            f"MODEL_VERSION must be a registered version number, got {version!r} "
            "(aliases such as 'champion' or 'latest' are not accepted)"
        )
    return f"models:/{name}/{version}"


def load_mlflow(settings: ServiceSettings, default_name: str) -> LoadedModel:
    """Load exactly ``models:/<MODEL_NAME>/<MODEL_VERSION>`` with ``mlflow.pyfunc``."""
    name = settings.model_name or default_name
    uri = model_uri(name, settings.model_version)
    prepare_mlflow_client_env()
    import mlflow  # deferred: heavy import, not needed in dummy mode
    from mlflow import MlflowClient

    if settings.mlflow_tracking_uri:
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    run_id = MlflowClient().get_model_version(name, str(settings.model_version)).run_id
    predictor = mlflow.pyfunc.load_model(uri)
    return LoadedModel(
        predictor=predictor,
        name=name,
        version=str(settings.model_version),
        source="mlflow",
        uri=uri,
        run_id=run_id,
    )


Loader = Callable[[ServiceSettings], LoadedModel]


def default_loader(default_name: str) -> Loader:
    """Loader for ``settings.model_source``."""

    def load(settings: ServiceSettings) -> LoadedModel:
        if settings.model_source == "dummy":
            return load_dummy(settings)
        return load_mlflow(settings, default_name)

    return load


class ModelState(StrEnum):
    """Lifecycle of the served model."""

    LOADING = "loading"
    RETRYING = "retrying"  # MODEL_LOAD_ATTEMPTS consecutive failures, still retrying
    READY = "ready"
    FAILED = "failed"


class ModelHolder:
    """Holds the served model and loads it in a background thread with retries."""

    def __init__(self, settings: ServiceSettings, loader: Loader, default_name: str = "") -> None:
        self._settings = settings
        self._loader = loader
        self._default_name = default_name
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._settled = threading.Event()
        self.state = ModelState.LOADING
        self.model: LoadedModel | None = None
        self.error: str | None = None
        self.attempts = 0
        self.load_seconds: float | None = None
        self.on_loaded: Callable[[LoadedModel], None] | None = None

    @property
    def ready(self) -> bool:
        """True once a model is loaded."""
        return self.state is ModelState.READY

    def start(self) -> None:
        """Start loading in a daemon thread."""
        self._thread = threading.Thread(target=self._run, name="model-loader", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Interrupt the retry backoff and wait briefly for the loader thread."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)

    def wait(self, timeout: float | None = None) -> bool:
        """Block until the state is ready, retrying or failed; False on timeout.

        Temporary errors are retried without limit, so the loader thread may never finish;
        ``retrying`` counts as settled and the caller can keep polling :attr:`ready`.
        """
        if self._thread is None:
            return False
        return self._settled.wait(timeout)

    def _run(self) -> None:
        s = self._settings
        started = time.perf_counter()
        backoff = s.model_load_backoff_s
        target = self._describe()
        log.info("loading model", extra={"model_target": target})
        while not self._stop.is_set():
            self.attempts += 1
            try:
                model = self._loader(s)
            except ModelConfigError as exc:
                self._fail(scrub(f"{type(exc).__name__}: {exc}"), target)
                return
            except Exception as exc:
                self.error = scrub(f"{type(exc).__name__}: {exc}")
                extra = {
                    "attempt": self.attempts,
                    "error": self.error,
                    "model_target": target,
                }
                if self.attempts < s.model_load_attempts:
                    log.error(
                        "model load attempt failed",
                        extra={**extra, "max_attempts": s.model_load_attempts},
                    )
                else:
                    # Temporary errors are retried without limit; from here on the state says so.
                    self.state = ModelState.RETRYING
                    log.warning(
                        "model load still failing, retrying",
                        extra={**extra, "retry_in_s": backoff},
                    )
                    self._settled.set()
                self._stop.wait(backoff)
                backoff = min(backoff * 2, s.model_load_backoff_max_s)
                continue
            self.model = model
            self.error = None
            self.load_seconds = time.perf_counter() - started
            if self.on_loaded is not None:
                self.on_loaded(model)
            self.state = ModelState.READY
            self._settled.set()
            log.info(
                "model loaded",
                extra={
                    "model_name": model.name,
                    "model_version": model.version,
                    "model_source": model.source,
                    "attempts": self.attempts,
                    "load_seconds": round(self.load_seconds, 3),
                },
            )
            return

    def _fail(self, error: str, target: str) -> None:
        self.error = error
        self.state = ModelState.FAILED
        self._settled.set()
        log.error(
            "MODEL NOT LOADED: service stays alive but /ready returns 503",
            extra={"error": error, "attempts": self.attempts, "model_target": target},
        )

    def _describe(self) -> str:
        s = self._settings
        if s.model_source == "dummy":
            return "dummy"
        tracking = redact_uri(s.mlflow_tracking_uri) or "<MLflow default>"
        name = s.model_name or self._default_name
        return f"mlflow models:/{name}/{s.model_version} @ {tracking}"
