"""Access to the monthly TLC trip files: the public CDN or a local mirror.

A :class:`TripSource` is built from a *base*: an ``http(s)://`` URL (the TLC CloudFront CDN)
or a local directory / ``file://`` URL with the same relative layout
(``trip-data/green_tripdata_YYYY-MM.parquet``). The I/O goes through a small
:class:`Transport` protocol so that unit tests can replace it with a fake.

Error model of a transport:

- :class:`SourceNotFound` -- the month is not published (HTTP 403/404, file absent);
- :class:`TransientSourceError` -- worth retrying (connection error, timeout, HTTP 429/5xx,
  a body shorter than its ``Content-Length``, a download that is not a complete Parquet file);
- :class:`SourceError` -- anything else (e.g. HTTP 401), not retried.

The CloudFront distribution answers **403** (not 404) for a month that is not published yet,
so both codes mean "not available".
"""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Protocol
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

import requests

from mlops_framework.common.config import SourceSettings
from mlops_framework.common.logging import get_logger
from mlops_framework.common.months import Month, month_range

log = get_logger(__name__)

_CHUNK = 1 << 20
_NOT_FOUND_CODES = {403, 404}
_RETRY_CODES = {408, 429, 500, 502, 503, 504}


class SourceError(Exception):
    """The source could not deliver a file (not retried)."""


class SourceNotFound(SourceError):
    """The requested file is not published at the source."""


class TransientSourceError(SourceError):
    """A failure that may succeed on a later attempt."""


@dataclass(frozen=True)
class SourceObject:
    """What the source says about one file (headers of a HEAD or GET)."""

    url: str
    size: int | None = None
    etag: str | None = None
    last_modified: str | None = None


class Transport(Protocol):
    """Minimal I/O used by :class:`TripSource`."""

    def head(self, url: str, timeout: float) -> SourceObject:
        """Metadata of ``url``; raises :class:`SourceNotFound` if it does not exist."""
        ...

    def fetch(self, url: str, sink: BinaryIO, timeout: float) -> SourceObject:
        """Stream the body of ``url`` into ``sink`` and return its metadata."""
        ...


# --------------------------------------------------------------------------- HTTP
class HttpTransport:
    """``requests``-based transport with streamed downloads."""

    def __init__(self, session: requests.Session | None = None, chunk_size: int = _CHUNK) -> None:
        self.session = session or requests.Session()
        self.chunk_size = chunk_size

    def _check_status(self, url: str, status: int) -> None:
        if status in _NOT_FOUND_CODES:
            raise SourceNotFound(f"{url}: HTTP {status}")
        if status in _RETRY_CODES:
            raise TransientSourceError(f"{url}: HTTP {status}")
        if status >= 400:
            raise SourceError(f"{url}: HTTP {status}")

    @staticmethod
    def _object(url: str, headers: dict[str, str]) -> SourceObject:
        length = headers.get("Content-Length")
        return SourceObject(
            url=url,
            size=int(length) if length and length.isdigit() else None,
            etag=headers.get("ETag"),
            last_modified=headers.get("Last-Modified"),
        )

    def head(self, url: str, timeout: float) -> SourceObject:
        try:
            resp = self.session.head(url, timeout=timeout, allow_redirects=True)
        except requests.RequestException as exc:
            raise TransientSourceError(f"{url}: {exc}") from exc
        self._check_status(url, resp.status_code)
        return self._object(url, dict(resp.headers))

    def fetch(self, url: str, sink: BinaryIO, timeout: float) -> SourceObject:
        try:
            with self.session.get(url, stream=True, timeout=timeout) as resp:
                self._check_status(url, resp.status_code)
                obj = self._object(url, dict(resp.headers))
                received = 0
                for chunk in resp.iter_content(chunk_size=self.chunk_size):
                    sink.write(chunk)
                    received += len(chunk)
        except requests.RequestException as exc:
            raise TransientSourceError(f"{url}: {exc}") from exc
        if obj.size is not None and received != obj.size:
            raise TransientSourceError(
                f"{url}: truncated body ({received} of {obj.size} bytes received)"
            )
        return obj


# --------------------------------------------------------------------------- local mirror
def local_path(url: str) -> Path:
    """Local path of a ``file://`` URL or a plain path string."""
    parsed = urlparse(url)
    if parsed.scheme == "file":
        return Path(url2pathname(unquote(parsed.path)))
    return Path(url)


class LocalTransport:
    """Reads files from a local directory (a mirror with the CDN's relative layout)."""

    def __init__(self, chunk_size: int = _CHUNK) -> None:
        self.chunk_size = chunk_size

    def head(self, url: str, timeout: float) -> SourceObject:
        path = local_path(url)
        if not path.is_file():
            raise SourceNotFound(f"{url}: no such file")
        return SourceObject(url=url, size=path.stat().st_size)

    def fetch(self, url: str, sink: BinaryIO, timeout: float) -> SourceObject:
        obj = self.head(url, timeout)
        try:
            with local_path(url).open("rb") as fh:
                shutil.copyfileobj(fh, sink, self.chunk_size)
        except OSError as exc:
            raise TransientSourceError(f"{url}: {exc}") from exc
        return obj


def is_http(base: str) -> bool:
    """Whether ``base`` is an HTTP(S) URL."""
    return urlparse(base).scheme in {"http", "https"}


# --------------------------------------------------------------------------- retries
@dataclass(frozen=True)
class RetryPolicy:
    """Bounded retries with exponential backoff for transient failures."""

    max_attempts: int = 3
    initial_backoff_s: float = 1.0
    multiplier: float = 2.0
    max_backoff_s: float = 30.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")

    def delays(self) -> list[float]:
        """Sleep before attempt 2, 3, ... (``max_attempts - 1`` values)."""
        return [
            min(self.initial_backoff_s * self.multiplier**i, self.max_backoff_s)
            for i in range(self.max_attempts - 1)
        ]

    def run[T](self, action: Callable[[int], T], sleep: Callable[[float], None]) -> T:
        """Call ``action(attempt)`` until it succeeds or the attempts are used up.

        Only :class:`TransientSourceError` is retried; the last one is re-raised.
        """
        delays = self.delays()
        for attempt in range(1, self.max_attempts + 1):
            try:
                return action(attempt)
            except TransientSourceError as exc:
                if attempt == self.max_attempts:
                    raise
                delay = delays[attempt - 1]
                log.warning(
                    "attempt %d/%d failed (%s); retrying in %.1fs",
                    attempt,
                    self.max_attempts,
                    exc,
                    delay,
                )
                sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover


# --------------------------------------------------------------------------- source
class TripSource:
    """Monthly trip files of one dataset at a base URL or local mirror."""

    def __init__(
        self,
        settings: SourceSettings,
        base: str | None = None,
        *,
        transport: Transport | None = None,
        retry: RetryPolicy | None = None,
        timeout_s: float | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self.base = (base or settings.base_url).rstrip("/\\")
        if transport is None:
            transport = HttpTransport() if is_http(self.base) else LocalTransport()
        self.transport = transport
        self.retry = retry or RetryPolicy()
        self.timeout_s = timeout_s if timeout_s is not None else settings.request_timeout_s
        self.sleep = sleep

    @property
    def dataset(self) -> str:
        return self.settings.dataset

    def __repr__(self) -> str:
        return f"TripSource({self.base!r})"

    def url(self, month: str | Month) -> str:
        """URL (or local path) of the monthly file."""
        return self.settings.trip_data_url(month, base_url=self.base)

    def head(self, month: str | Month) -> SourceObject | None:
        """Metadata of the monthly file, or ``None`` if it is not published."""
        url = self.url(month)

        def attempt(_: int) -> SourceObject | None:
            try:
                return self.transport.head(url, self.timeout_s)
            except SourceNotFound:
                return None

        return self.retry.run(attempt, self.sleep)

    def available(self, month: str | Month) -> bool:
        """Whether the monthly file is published."""
        return self.head(month) is not None

    def available_months(self, start: str | Month, end: str | Month) -> list[Month]:
        """Published months in ``[start, end]``."""
        return [m for m in month_range(start, end) if self.available(m)]

    def latest_available(self, since: str | Month, max_probe: int = 36) -> Month | None:
        """Newest month of the unbroken run of published months starting at ``since``.

        Probes ``since``, ``since+1``, ... until a month is missing (at most ``max_probe``
        months). Returns ``None`` if ``since`` itself is not published.
        """
        current = Month.parse(since)
        latest: Month | None = None
        for _ in range(max_probe):
            if not self.available(current):
                break
            latest = current
            current = current + 1
        return latest

    def download(
        self,
        month: str | Month,
        target: Path,
        verify: Callable[[Path, SourceObject], None] | None = None,
    ) -> SourceObject:
        """Download the monthly file to ``target`` with retries.

        ``verify(path, obj)`` runs after every attempt; raising
        :class:`TransientSourceError` there (e.g. for an unreadable Parquet footer) makes
        the attempt count as failed. Raises :class:`SourceNotFound` immediately for a month
        that is not published.
        """
        url = self.url(month)

        def attempt(n: int) -> SourceObject:
            log.info("downloading %s (attempt %d)", url, n)
            with target.open("wb") as sink:
                obj = self.transport.fetch(url, sink, self.timeout_s)
            if verify is not None:
                verify(target, obj)
            return obj

        return self.retry.run(attempt, self.sleep)
