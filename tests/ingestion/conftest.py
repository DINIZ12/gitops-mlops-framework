"""Fixtures for ingestion tests: a local TLC mirror with synthetic files and a fake transport."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

import pytest

from mlops_framework.common.config import BaseConfig
from mlops_framework.ingestion.source import (
    RetryPolicy,
    SourceNotFound,
    SourceObject,
    TripSource,
)
from synth import make_raw_batch, write_raw_parquet


class FakeTransport:
    """In-memory transport: ``files`` maps URL -> bytes; ``failures`` are consumed per fetch.

    A failure is either an exception to raise or ``bytes`` to deliver instead of the real
    body while still announcing the real size (a silently truncated download).
    """

    def __init__(self, files: dict[str, bytes] | None = None) -> None:
        self.files: dict[str, bytes] = dict(files or {})
        self.failures: dict[str, list[Exception | bytes]] = {}
        self.head_calls: list[str] = []
        self.fetch_calls: list[str] = []

    def _object(self, url: str) -> SourceObject:
        body = self.files[url]
        return SourceObject(
            url=url,
            size=len(body),
            etag=f'"{hashlib.md5(body).hexdigest()}"',
            last_modified="Mon, 20 Mar 2023 20:46:53 GMT",
        )

    def head(self, url: str, timeout: float) -> SourceObject:
        self.head_calls.append(url)
        if url not in self.files:
            raise SourceNotFound(url)
        return self._object(url)

    def fetch(self, url: str, sink: BinaryIO, timeout: float) -> SourceObject:
        self.fetch_calls.append(url)
        if url not in self.files:
            raise SourceNotFound(url)
        queue = self.failures.get(url) or []
        if queue:
            failure = queue.pop(0)
            if isinstance(failure, Exception):
                raise failure
            sink.write(failure)
            return SourceObject(url=url, size=None)
        sink.write(self.files[url])
        return self._object(url)


@pytest.fixture
def parquet_bytes(tmp_path: Path) -> Callable[..., bytes]:
    """Factory: bytes of a synthetic raw Parquet file for ``(month, n, seed)``."""

    def factory(month: str, n: int = 400, seed: int = 0) -> bytes:
        path = tmp_path / "synth" / f"{month}-{n}-{seed}.parquet"
        write_raw_parquet(make_raw_batch(month, n=n, seed=seed), path, era="2023")
        return path.read_bytes()

    return factory


@pytest.fixture
def fake_transport() -> type[FakeTransport]:
    """The :class:`FakeTransport` class (test modules cannot import this conftest)."""
    return FakeTransport


@pytest.fixture
def no_sleep() -> list[float]:
    """Recorded backoff delays (nothing actually sleeps)."""
    return []


@pytest.fixture
def mirror(tmp_path: Path) -> Path:
    """A local mirror directory with synthetic 2024-01 and 2024-02 files."""
    root = tmp_path / "mirror"
    for i, month in enumerate(["2024-01", "2024-02"]):
        target = root / "trip-data" / f"green_tripdata_{month}.parquet"
        write_raw_parquet(make_raw_batch(month, n=300 + 100 * i, seed=i), target, era="2023")
    return root


@pytest.fixture
def make_source(base_config: BaseConfig, no_sleep: list[float]) -> Callable[..., TripSource]:
    """Factory for a :class:`TripSource` that records instead of sleeping."""

    def factory(base: str, transport: object | None = None, attempts: int = 3) -> TripSource:
        return TripSource(
            base_config.source,
            base,
            transport=transport,  # type: ignore[arg-type]
            retry=RetryPolicy(max_attempts=attempts, initial_backoff_s=1.0),
            sleep=no_sleep.append,
        )

    return factory
