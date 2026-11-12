from __future__ import annotations

import io
from pathlib import Path

import pytest
import requests

from mlops_framework.common.months import Month
from mlops_framework.ingestion.source import (
    HttpTransport,
    LocalTransport,
    RetryPolicy,
    SourceError,
    SourceNotFound,
    TransientSourceError,
    is_http,
    local_path,
)

BASE = "https://cdn.example"


def url(month: str) -> str:
    return f"{BASE}/trip-data/green_tripdata_{month}.parquet"


# --------------------------------------------------------------------------- retry policy
def test_retry_delays_are_exponential_and_capped() -> None:
    policy = RetryPolicy(max_attempts=5, initial_backoff_s=1.0, multiplier=3.0, max_backoff_s=10)
    assert policy.delays() == [1.0, 3.0, 9.0, 10.0]


def test_retry_policy_needs_one_attempt() -> None:
    with pytest.raises(ValueError, match="max_attempts"):
        RetryPolicy(max_attempts=0)


def test_download_retries_transient_errors_then_succeeds(
    fake_transport, make_source, no_sleep, tmp_path: Path
) -> None:
    transport = fake_transport({url("2024-01"): b"payload"})
    transport.failures[url("2024-01")] = [
        TransientSourceError("connection reset"),
        TransientSourceError("HTTP 503"),
    ]
    source = make_source(BASE, transport)
    obj = source.download("2024-01", tmp_path / "f.parquet")
    assert obj.size == len(b"payload")
    assert (tmp_path / "f.parquet").read_bytes() == b"payload"
    assert len(transport.fetch_calls) == 3
    assert no_sleep == [1.0, 2.0]


def test_download_gives_up_after_max_attempts(
    fake_transport, make_source, no_sleep, tmp_path: Path
) -> None:
    transport = fake_transport({url("2024-01"): b"payload"})
    transport.failures[url("2024-01")] = [TransientSourceError(f"timeout {i}") for i in range(5)]
    source = make_source(BASE, transport, attempts=3)
    with pytest.raises(TransientSourceError, match="timeout 2"):
        source.download("2024-01", tmp_path / "f.parquet")
    assert len(transport.fetch_calls) == 3
    assert no_sleep == [1.0, 2.0]


def test_failed_verification_counts_as_failed_attempt(
    fake_transport, make_source, tmp_path: Path
) -> None:
    transport = fake_transport({url("2024-01"): b"good"})
    transport.failures[url("2024-01")] = [b"go"]
    source = make_source(BASE, transport)

    def verify(path: Path, obj) -> None:
        if path.read_bytes() != b"good":
            raise TransientSourceError("short")

    source.download("2024-01", tmp_path / "f", verify=verify)
    assert len(transport.fetch_calls) == 2


def test_permanent_errors_are_not_retried(
    fake_transport, make_source, no_sleep, tmp_path: Path
) -> None:
    transport = fake_transport({url("2024-01"): b"x"})
    transport.failures[url("2024-01")] = [SourceError("HTTP 401")]
    with pytest.raises(SourceError, match="401"):
        make_source(BASE, transport).download("2024-01", tmp_path / "f")
    assert len(transport.fetch_calls) == 1
    assert no_sleep == []


def test_missing_month_is_not_retried(fake_transport, make_source, tmp_path: Path) -> None:
    transport = fake_transport()
    source = make_source(BASE, transport)
    assert source.head("2024-01") is None
    assert not source.available("2024-01")
    assert transport.head_calls == [url("2024-01")] * 2  # one call each, no retry
    with pytest.raises(SourceNotFound):
        source.download("2024-01", tmp_path / "f")
    assert len(transport.fetch_calls) == 1


# --------------------------------------------------------------------------- availability
def test_available_months_and_latest(fake_transport, make_source) -> None:
    transport = fake_transport({url(m): b"x" for m in ["2024-01", "2024-02", "2024-03", "2024-05"]})
    source = make_source(BASE, transport)
    assert source.available_months("2023-12", "2024-06") == [
        Month(2024, 1),
        Month(2024, 2),
        Month(2024, 3),
        Month(2024, 5),
    ]
    assert source.latest_available("2024-01") == Month(2024, 3)
    assert source.latest_available("2023-12") is None
    assert source.latest_available("2024-01", max_probe=2) == Month(2024, 2)


def test_url_uses_configured_layout(fake_transport, make_source) -> None:
    source = make_source(BASE + "/", fake_transport())
    assert source.url("2026-09") == url("2026-09")


# --------------------------------------------------------------------------- local mirror
def test_local_source_reads_plain_dir_and_file_url(make_source, mirror: Path) -> None:
    expected = (mirror / "trip-data" / "green_tripdata_2024-01.parquet").read_bytes()
    for base in (str(mirror), mirror.as_uri()):
        source = make_source(base)
        assert isinstance(source.transport, LocalTransport)
        assert source.available("2024-01")
        assert not source.available("2024-03")
        assert source.head("2024-01").size == len(expected)
        sink = io.BytesIO()
        source.transport.fetch(source.url("2024-01"), sink, 1.0)
        assert sink.getvalue() == expected


def test_local_path_and_is_http(tmp_path: Path) -> None:
    assert local_path(tmp_path.as_uri()) == tmp_path
    assert local_path(str(tmp_path)) == tmp_path
    assert is_http("https://d37ci6vzurychx.cloudfront.net")
    assert not is_http(str(tmp_path))
    assert not is_http(tmp_path.as_uri())


# --------------------------------------------------------------------------- HTTP transport
class _Response:
    def __init__(self, status: int, body: bytes = b"", headers: dict | None = None, fail_at=None):
        self.status_code = status
        self.body = body
        self.headers = headers or {}
        self.fail_at = fail_at

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None

    def iter_content(self, chunk_size: int):
        for i in range(0, len(self.body), 2):
            if self.fail_at is not None and i >= self.fail_at:
                raise requests.exceptions.ChunkedEncodingError("connection broken")
            yield self.body[i : i + 2]


class _Session:
    def __init__(self, response: _Response | Exception) -> None:
        self.response = response

    def _reply(self) -> _Response:
        if isinstance(self.response, Exception):
            raise self.response
        return self.response

    def head(self, url, timeout, allow_redirects):
        return self._reply()

    def get(self, url, stream, timeout):
        assert stream is True
        return self._reply()


def test_http_head_ok_and_headers() -> None:
    headers = {"Content-Length": "10", "ETag": '"abc"', "Last-Modified": "Thu, 29 Oct 2026"}
    obj = HttpTransport(_Session(_Response(200, headers=headers))).head(url("2026-09"), 1.0)
    assert (obj.size, obj.etag, obj.last_modified) == (10, '"abc"', "Thu, 29 Oct 2026")


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (403, SourceNotFound),
        (404, SourceNotFound),
        (503, TransientSourceError),
        (429, TransientSourceError),
        (401, SourceError),
    ],
)
def test_http_status_mapping(status: int, error: type[Exception]) -> None:
    transport = HttpTransport(_Session(_Response(status)))
    with pytest.raises(error) as info:
        transport.head(url("2026-10"), 1.0)
    assert type(info.value) is error


def test_http_connection_error_is_transient() -> None:
    transport = HttpTransport(_Session(requests.exceptions.ConnectTimeout("slow")))
    with pytest.raises(TransientSourceError):
        transport.head(url("2026-09"), 1.0)


def test_http_fetch_streams_body() -> None:
    body = b"0123456789"
    transport = HttpTransport(_Session(_Response(200, body, {"Content-Length": "10"})))
    sink = io.BytesIO()
    obj = transport.fetch(url("2024-01"), sink, 1.0)
    assert sink.getvalue() == body
    assert obj.size == 10


def test_http_fetch_short_body_is_transient() -> None:
    transport = HttpTransport(_Session(_Response(200, b"01234", {"Content-Length": "10"})))
    with pytest.raises(TransientSourceError, match="truncated"):
        transport.fetch(url("2024-01"), io.BytesIO(), 1.0)


def test_http_fetch_broken_stream_is_transient() -> None:
    response = _Response(200, b"0123456789", {"Content-Length": "10"}, fail_at=4)
    with pytest.raises(TransientSourceError, match="connection broken"):
        HttpTransport(_Session(response)).fetch(url("2024-01"), io.BytesIO(), 1.0)
