"""Small clients of the model API, the Airflow REST API and the object store.

Every client takes an injectable transport (:class:`mlops_framework.promotion.http.Transport`
for HTTP, an ``S3Like`` object for uploads), so the driver runs offline against fakes. Every
request has a time-out. Error texts name the method, the path and the status, never a header,
a password, a token or a key; :class:`Redactor` removes known secret values from any text that
goes to a log line, an exception or a result file.
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from mlops_framework.promotion.http import (
    HttpResponse,
    RequestsTransport,
    RetryPolicy,
    Transport,
    TransportError,
    send,
)

log = logging.getLogger("harness.replay")

TRAFFIC_CLASS_HEADER = "X-Traffic-Class"
PREDICT_PATH = "/v1/predict"
#: Airflow run states after which a run does not change any more.
FINAL_STATES = frozenset({"success", "failed"})
ACTIVE_STATES = ("queued", "running")


class ReplayError(RuntimeError):
    """The replay stops here (exit code 1); a later ``--resume`` continues."""


class ServiceError(ReplayError):
    """A service gave a server error or no answer."""


class Redactor:
    """Replaces known secret values by ``***`` in any text."""

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        self._secrets: list[str] = []
        self.add(*secrets)

    def add(self, *secrets: str | None) -> None:
        for value in secrets:
            if value and len(value) >= 3 and value not in self._secrets:
                self._secrets.append(value)
        self._secrets.sort(key=len, reverse=True)

    def __call__(self, text: object) -> str:
        out = str(text)
        for value in self._secrets:
            out = out.replace(value, "***")
        return out


def read_env_file(path: Path) -> dict[str, str]:
    """``KEY=VALUE`` lines of a dotenv file (quotes around a value removed)."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            values[key.strip()] = value.strip().strip('"').strip("'")
    return values


# --------------------------------------------------------------------------- model API
@dataclass
class PredictResult:
    """Answer of one ``POST /v1/predict``.

    ``status`` is ``accepted`` (HTTP 200) or ``refused`` (HTTP 422, request validation);
    ``refused`` maps the index of every refused trip of the request to its reasons
    (``field:type``); ``other`` holds reasons that name no trip.
    """

    status: str
    trips: int
    version: str | None = None
    refused: dict[int, str] = field(default_factory=dict)
    other: list[str] = field(default_factory=list)
    seconds: float = 0.0


def refused_trips(body: Any) -> tuple[dict[int, str], list[str]]:
    """Trip indices and reasons of a 422 body ``{"detail": [{"loc": [...], "type": ...}]}``."""
    per_trip: dict[int, set[str]] = {}
    other: list[str] = []
    details = body.get("detail") if isinstance(body, Mapping) else None
    for item in details if isinstance(details, list) else []:
        loc = list(item.get("loc") or []) if isinstance(item, Mapping) else []
        kind = str(item.get("type")) if isinstance(item, Mapping) else "unknown"
        if len(loc) >= 3 and loc[0] == "body" and loc[1] == "trips" and isinstance(loc[2], int):
            name = str(loc[3]) if len(loc) > 3 else "trip"
            per_trip.setdefault(loc[2], set()).add(f"{name}:{kind}")
        else:
            other.append(f"{'.'.join(str(p) for p in loc)}:{kind}")
    return {i: "|".join(sorted(r)) for i, r in sorted(per_trip.items())}, other


class ModelApiClient:
    """``POST /v1/predict`` of the model API.

    Only an answer 503 (model not ready, nothing logged) is tried again, at most
    ``not_ready_tries`` times; a time-out, a connection error or another server error raises
    :class:`ServiceError` at once, because a repeated request could log the same trips twice.
    """

    def __init__(
        self,
        base: str,
        transport: Transport | None = None,
        *,
        timeout_s: float = 30.0,
        not_ready_tries: int = 3,
        not_ready_wait_s: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.base = base.rstrip("/")
        self.transport = transport or RequestsTransport()
        self.timeout_s = timeout_s
        self.not_ready_tries = max(1, not_ready_tries)
        self.not_ready_wait_s = not_ready_wait_s
        self.sleep = sleep
        self.clock = clock

    def predict(
        self, trips: Sequence[Mapping[str, Any]], traffic_class: str = "live"
    ) -> PredictResult:
        """Send ``trips`` as one request; 200 and 422 are results, anything else raises."""
        headers = {TRAFFIC_CLASS_HEADER: traffic_class, "Accept": "application/json"}
        label = f"POST {PREDICT_PATH}"
        started = self.clock()
        for attempt in range(1, self.not_ready_tries + 1):
            try:
                resp = self.transport.request(
                    "POST",
                    f"{self.base}{PREDICT_PATH}",
                    headers=headers,
                    json_body={"trips": list(trips)},
                    timeout=self.timeout_s,
                )
            except TransportError as exc:
                raise ServiceError(f"{label}: no answer ({exc})") from None
            seconds = self.clock() - started
            if resp.status == 200:
                body = resp.body if isinstance(resp.body, Mapping) else {}
                model = body.get("model") if isinstance(body.get("model"), Mapping) else {}
                version = model.get("version") if model else None
                return PredictResult(
                    "accepted",
                    len(trips),
                    None if version is None else str(version),
                    seconds=seconds,
                )
            if resp.status == 422:
                per_trip, other = refused_trips(resp.body)
                return PredictResult(
                    "refused", len(trips), refused=per_trip, other=other, seconds=seconds
                )
            if resp.status == 503 and attempt < self.not_ready_tries:
                log.warning("%s: HTTP 503 (not ready); retry %d", label, attempt)
                self.sleep(self.not_ready_wait_s * attempt)
                continue
            raise ServiceError(f"{label}: HTTP {resp.status}")
        raise AssertionError("unreachable")  # pragma: no cover


# --------------------------------------------------------------------------- Airflow
class AirflowClient:
    """The Airflow 3 REST API (``/api/v2``) with a JWT of a user (``POST /auth/token``).

    GET requests are retried on connection errors and 5xx answers (bounded); a run is started
    with a run id chosen by the caller, so a repeated start of the same run is detected
    (HTTP 409) and never creates a second run. An expired token (HTTP 401) is renewed once.
    """

    def __init__(
        self,
        base: str,
        username: str,
        password: str,
        transport: Transport | None = None,
        *,
        policy: RetryPolicy | None = None,
        sleep: Callable[[float], None] = time.sleep,
        redact: Redactor | None = None,
    ) -> None:
        self.base = base.rstrip("/")
        self._username = username
        self._password = password
        self.transport = transport or RequestsTransport()
        self.policy = policy or RetryPolicy(attempts=4, backoff_s=2.0, max_wait_s=30.0)
        self.sleep = sleep
        self.redact = redact or Redactor()
        self.redact.add(password)
        self._token: str | None = None

    def __repr__(self) -> str:
        return f"AirflowClient({self.base!r})"

    # -- plumbing
    def login(self) -> None:
        """Get a token; raise :class:`ReplayError` when the login is refused."""
        try:
            resp = send(
                self.transport,
                "POST",
                f"{self.base}/auth/token",
                headers={"Content-Type": "application/json"},
                json_body={"username": self._username, "password": self._password},
                policy=self.policy,
                sleep=self.sleep,
                label="POST /auth/token",
            )
        except TransportError as exc:
            raise ServiceError(self.redact(f"Airflow login: {exc}")) from None
        token = resp.body.get("access_token") if isinstance(resp.body, Mapping) else None
        if resp.status not in (200, 201) or not token:
            raise ReplayError(f"Airflow login refused: HTTP {resp.status}")
        self._token = str(token)
        self.redact.add(self._token)

    def call(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        params: Mapping[str, Any] | None = None,
        ok: Sequence[int] = (200,),
    ) -> HttpResponse:
        """One request; answers outside ``ok`` raise :class:`ReplayError` (or ServiceError)."""
        if self._token is None:
            self.login()
        label = f"{method} {path}"
        for renewed in (False, True):
            try:
                resp = send(
                    self.transport,
                    method,
                    f"{self.base}{path}",
                    headers={"Authorization": f"Bearer {self._token}"},
                    json_body=json_body,
                    params=params,
                    policy=self.policy if method == "GET" else _single(self.policy),
                    sleep=self.sleep,
                    label=label,
                )
            except TransportError as exc:
                raise ServiceError(self.redact(f"Airflow {exc}")) from None
            if resp.status == 401 and not renewed:
                self.login()
                continue
            if resp.status in ok:
                return resp
            detail = resp.body.get("detail") if isinstance(resp.body, Mapping) else None
            text = f"Airflow {label}: HTTP {resp.status}" + (f" ({detail})" if detail else "")
            error = ServiceError if resp.status >= 500 else ReplayError
            raise error(self.redact(text)[:500])
        raise AssertionError("unreachable")  # pragma: no cover

    # -- API
    def dag(self, dag_id: str) -> dict[str, Any]:
        """``GET /api/v2/dags/{dag_id}``."""
        return dict(self.call("GET", f"/api/v2/dags/{dag_id}").body or {})

    def trigger(self, dag_id: str, run_id: str, conf: Mapping[str, Any]) -> dict[str, Any]:
        """Start run ``run_id`` of ``dag_id`` with ``conf`` (an existing run is returned)."""
        body = {"dag_run_id": run_id, "logical_date": None, "conf": dict(conf)}
        resp = self.call("POST", f"/api/v2/dags/{dag_id}/dagRuns", json_body=body, ok=(200, 409))
        if resp.status == 409:
            log.info("run %s of %s exists already", run_id, dag_id)
            return self.run(dag_id, run_id)
        return dict(resp.body or {})

    def run(self, dag_id: str, run_id: str) -> dict[str, Any]:
        """One DAG run."""
        return dict(self.call("GET", f"/api/v2/dags/{dag_id}/dagRuns/{run_id}").body or {})

    def find_run(self, dag_id: str, run_id: str) -> dict[str, Any] | None:
        """One DAG run, or ``None`` when it does not exist."""
        resp = self.call("GET", f"/api/v2/dags/{dag_id}/dagRuns/{run_id}", ok=(200, 404))
        return None if resp.status == 404 else dict(resp.body or {})

    def runs(
        self,
        dag_id: str,
        *,
        states: Sequence[str] | None = None,
        run_after_gte: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Runs of ``dag_id`` (filters as the API offers them; checked again by the caller)."""
        params: dict[str, Any] = {"limit": limit, "order_by": "-run_after"}
        if states:
            params["state"] = list(states)
        if run_after_gte:
            params["run_after_gte"] = run_after_gte
        body = self.call("GET", f"/api/v2/dags/{dag_id}/dagRuns", params=params).body or {}
        return [dict(r) for r in body.get("dag_runs", [])]

    def task_instances(self, dag_id: str, run_id: str) -> list[dict[str, Any]]:
        """Task instances of one run."""
        path = f"/api/v2/dags/{dag_id}/dagRuns/{run_id}/taskInstances"
        body = self.call("GET", path, params={"limit": 100}).body or {}
        return [dict(t) for t in body.get("task_instances", [])]

    def result(self, dag_id: str, run_id: str, task_id: str) -> Any:
        """The ``return_value`` XCom of a task, or ``None`` when it has none."""
        path = (
            f"/api/v2/dags/{dag_id}/dagRuns/{run_id}/taskInstances/{task_id}"
            "/xcomEntries/return_value"
        )
        resp = self.call("GET", path, params={"deserialize": True}, ok=(200, 404))
        if resp.status == 404 or not isinstance(resp.body, Mapping):
            return None
        return resp.body.get("value")


def _single(policy: RetryPolicy) -> RetryPolicy:
    """The policy with one try: a POST is never repeated blindly."""
    return RetryPolicy(attempts=1, timeout_s=policy.timeout_s)


# --------------------------------------------------------------------------- object store
class S3Like(Protocol):
    """The part of a boto3 S3 client the upload uses (a fake one in the tests)."""

    def head_object(self, **kwargs: Any) -> dict[str, Any]: ...

    def upload_file(
        self, Filename: str, Bucket: str, Key: str, ExtraArgs: dict[str, Any]
    ) -> None: ...


def file_sha256(path: Path) -> str:
    """sha256 of a file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class ObjectStoreClient:
    """Uploads a file to a bucket, with its sha256 as user metadata ``sha256``.

    Same convention as ``scripts/publish_mirror.py``: an object with the same size and sha256
    is not uploaded again. The default client is boto3 (path-style addressing, time-outs and
    three tries).
    """

    def __init__(
        self,
        endpoint: str,
        access_key: str,
        secret_key: str,
        region: str = "us-east-1",
        client: S3Like | None = None,
        redact: Redactor | None = None,
    ) -> None:
        self.endpoint = endpoint
        self.redact = redact or Redactor()
        self.redact.add(access_key, secret_key)
        self._client = client
        self._factory = (access_key, secret_key, region)

    def __repr__(self) -> str:
        return f"ObjectStoreClient({self.endpoint!r})"

    def client(self) -> S3Like:
        if self._client is None:
            import boto3
            from botocore.config import Config

            access_key, secret_key, region = self._factory
            self._client = boto3.client(
                "s3",
                endpoint_url=self.endpoint,
                aws_access_key_id=access_key,
                aws_secret_access_key=secret_key,
                region_name=region,
                config=Config(
                    s3={"addressing_style": "path"},
                    retries={"max_attempts": 3},
                    connect_timeout=10,
                    read_timeout=120,
                ),
            )
        return self._client

    def upload(self, bucket: str, key: str, path: Path) -> dict[str, Any]:
        """Upload ``path`` to ``bucket/key`` unless it is there already; the result."""
        size, sha = path.stat().st_size, file_sha256(path)
        client = self.client()
        try:
            before = _head(client, bucket, key)
            if before and before["size"] == size and before["sha256"] == sha:
                status = "unchanged"
            else:
                client.upload_file(
                    Filename=str(path),
                    Bucket=bucket,
                    Key=key,
                    ExtraArgs={"Metadata": {"sha256": sha}},
                )
                status = "uploaded" if before is None else "replaced"
        except ReplayError:
            raise
        except Exception as exc:  # botocore errors; the text never holds the key pair
            text = f"upload {bucket}/{key}: {type(exc).__name__}: {exc}"
            raise ServiceError(self.redact(text)) from None
        return {"bucket": bucket, "key": key, "status": status, "bytes": size, "sha256": sha}


def _head(client: S3Like, bucket: str, key: str) -> dict[str, Any] | None:
    try:
        head = client.head_object(Bucket=bucket, Key=key)
    except Exception as exc:
        response = getattr(exc, "response", None) or {}
        if response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise
    return {
        "size": head.get("ContentLength"),
        "sha256": (head.get("Metadata") or {}).get("sha256"),
    }
