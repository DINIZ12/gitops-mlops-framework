"""HTTP transport with a timeout on every request and bounded retries.

The transport is injected so that tests run against in-memory fakes of the GitHub and
Kubernetes APIs. Error messages name the method, the path and the status, never a request
header: authorisation tokens stay out of logs and exceptions.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from typing import Any, Protocol

from mlops_framework.common.logging import get_logger

log = get_logger(__name__)

#: Status codes that are retried (with ``429`` and rate-limited ``403`` answers).
TRANSIENT_STATUS = frozenset({500, 502, 503, 504})


class TransportError(Exception):
    """The request did not produce an HTTP answer (connection refused, time-out, ...)."""


@dataclass(frozen=True)
class HttpResponse:
    """Status, lower-case headers and the parsed JSON body (``None`` if there is none)."""

    status: int
    headers: Mapping[str, str] = field(default_factory=dict)
    body: Any = None

    def header(self, name: str) -> str | None:
        """Header value by case-insensitive name."""
        return self.headers.get(name.lower())

    @property
    def message(self) -> str:
        """The ``message`` field of an error body, if any."""
        if isinstance(self.body, Mapping):
            return str(self.body.get("message") or "")
        return ""


class Transport(Protocol):
    """Sends one request and returns the answer; raises :class:`TransportError` without one."""

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str],
        json_body: Any = None,
        params: Mapping[str, Any] | None = None,
        timeout: float,
    ) -> HttpResponse: ...


class RequestsTransport:
    """:class:`Transport` on a ``requests`` session.

    ``verify`` is passed to ``requests`` (``True``, ``False`` or the path of a CA bundle).
    """

    def __init__(self, verify: bool | str = True) -> None:
        import requests

        self._requests = requests
        self.session = requests.Session()
        self.verify = verify

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str],
        json_body: Any = None,
        params: Mapping[str, Any] | None = None,
        timeout: float,
    ) -> HttpResponse:
        try:
            resp = self.session.request(
                method,
                url,
                headers=dict(headers),
                json=json_body,
                params=dict(params) if params else None,
                timeout=timeout,
                verify=self.verify,
            )
        except self._requests.RequestException as exc:
            # The exception text names the host and the reason, not the headers.
            raise TransportError(f"{type(exc).__name__}: {exc}") from None
        try:
            body = resp.json() if resp.content else None
        except ValueError:
            body = None
        return HttpResponse(
            status=resp.status_code,
            headers={k.lower(): v for k, v in resp.headers.items()},
            body=body,
        )


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded retries: ``attempts`` tries in all, exponential back-off capped at ``max_wait_s``."""

    attempts: int = 5
    backoff_s: float = 2.0
    max_wait_s: float = 60.0
    timeout_s: float = 30.0
    """Timeout of every single request."""


def is_rate_limited(resp: HttpResponse) -> bool:
    """GitHub's primary (``x-ratelimit-remaining: 0``) or secondary rate limit."""
    if resp.status == 429:
        return True
    if resp.status != 403:
        return False
    return resp.header("x-ratelimit-remaining") == "0" or "rate limit" in resp.message.lower()


def is_transient(resp: HttpResponse) -> bool:
    """Whether the answer is worth another try."""
    return resp.status in TRANSIENT_STATUS or is_rate_limited(resp)


def retry_wait(resp: HttpResponse | None, attempt: int, policy: RetryPolicy, now: float) -> float:
    """Seconds to wait before the next try (server hints first, else exponential back-off)."""
    wait = policy.backoff_s * 2 ** (attempt - 1)
    if resp is not None:
        retry_after = resp.header("retry-after")
        reset = resp.header("x-ratelimit-reset")
        if retry_after:
            try:
                wait = float(retry_after)
            except ValueError:
                with contextlib.suppress(TypeError, ValueError):
                    wait = parsedate_to_datetime(retry_after).timestamp() - now
        elif reset and resp.header("x-ratelimit-remaining") == "0":
            with contextlib.suppress(ValueError):
                wait = float(reset) - now + 1
    return max(0.0, min(wait, policy.max_wait_s))


def send(
    transport: Transport,
    method: str,
    url: str,
    *,
    headers: Mapping[str, str],
    json_body: Any = None,
    params: Mapping[str, Any] | None = None,
    policy: RetryPolicy,
    sleep: Callable[[float], None] = time.sleep,
    wall_clock: Callable[[], float] = time.time,
    label: str,
) -> HttpResponse:
    """Send with retries on transport errors and transient answers.

    Returns the last answer (also a transient one once the tries are used up); raises
    :class:`TransportError` if the last try produced no answer. ``label`` (method and path)
    is the only request detail that goes into logs and errors.
    """
    for attempt in range(1, policy.attempts + 1):
        last = attempt == policy.attempts
        try:
            resp = transport.request(
                method,
                url,
                headers=headers,
                json_body=json_body,
                params=params,
                timeout=policy.timeout_s,
            )
        except TransportError as exc:
            if last:
                raise TransportError(f"{label}: {exc} (after {attempt} tries)") from None
            wait = retry_wait(None, attempt, policy, wall_clock())
            log.warning("%s: %s; retry %d in %.1f s", label, exc, attempt, wait)
            sleep(wait)
            continue
        if not is_transient(resp) or last:
            return resp
        wait = retry_wait(resp, attempt, policy, wall_clock())
        log.warning("%s: HTTP %d; retry %d in %.1f s", label, resp.status, attempt, wait)
        sleep(wait)
    raise AssertionError("unreachable")  # pragma: no cover
