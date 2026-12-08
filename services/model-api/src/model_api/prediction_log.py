"""Prediction log: one JSON line per predicted trip, written by a background thread.

Request handlers only put records on a bounded in-memory queue (``put_nowait``), so logging
never blocks a request and can never fail it: when the queue is full or the sink raises, the
record is dropped and counted in ``model_api_prediction_log_dropped_total``. The writer
thread serialises and writes the records to stdout or to an append-only file and flushes
after each drained burst. On shutdown the queue is drained before the sink is closed.

The ``s3`` sink buffers the records in the writer thread and uploads them as gzip-compressed
JSON-lines objects, one object per (pick-up date, model version) group and flush (see
:class:`S3Batcher`). A flush happens when ``flush_records`` records are buffered, when
``flush_seconds`` have passed since the oldest buffered record, and at shutdown.
"""

from __future__ import annotations

import gzip
import json
import queue
import sys
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

from model_api.logging_setup import get_logger

log = get_logger(__name__)
_STOP = object()
SINKS = ("stdout", "file", "s3")
UPLOAD_ATTEMPTS = 3
UPLOAD_BACKOFF_S: tuple[float, ...] = (0.2, 0.5)


@dataclass(frozen=True)
class S3Settings:
    """Where and how often the ``s3`` sink writes."""

    bucket: str = "predictions"
    prefix: str = "green"
    endpoint_url: str | None = None
    region: str = "us-east-1"
    flush_seconds: float = 5.0
    flush_records: int = 2000
    max_pending_records: int = 50_000
    writer_id: str = "writer"


@dataclass
class SinkHooks:
    """Callbacks that feed the metrics; every one is optional."""

    on_drop: Callable[[int], None] | None = None
    on_written: Callable[[int], None] | None = None
    on_object: Callable[[], None] | None = None
    on_upload_failure: Callable[[], None] | None = None
    on_pending: Callable[[int], None] | None = None
    on_flush: Callable[[float], None] | None = None


def _call(fn: Callable[..., None] | None, *args: Any) -> None:
    if fn is not None:
        fn(*args)


def make_s3_client(settings: S3Settings) -> Any:
    """boto3 S3 client with path-style addressing and short timeouts.

    Credentials come from the standard ``AWS_*`` variables only. boto3 is imported here, so
    the stdout and file sinks never load it.
    """
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=settings.endpoint_url,
        region_name=settings.region,
        config=Config(
            s3={"addressing_style": "path"},
            connect_timeout=3,
            read_timeout=10,
            retries={"max_attempts": 1},
        ),
    )


@dataclass
class S3Batcher:
    """Buffer, group and upload records. Used by the writer thread only (not thread-safe).

    ``clock`` (monotonic seconds) drives the flush timer, ``now`` (UTC datetime) the time part
    of the object keys and ``sleep`` the backoff between upload attempts; tests inject all
    three. The boto3 client is created on the first upload.
    """

    settings: S3Settings
    hooks: SinkHooks = field(default_factory=SinkHooks)
    client_factory: Callable[[], Any] | None = None
    clock: Callable[[], float] = time.monotonic
    now: Callable[[], datetime] = lambda: datetime.now(UTC)
    sleep: Callable[[float], None] = time.sleep
    pending: list[dict[str, Any]] = field(default_factory=list)
    sequence: int = 0
    _client: Any = None
    _oldest_at: float = 0.0
    _not_before: float = 0.0

    def add(self, records: list[dict[str, Any]]) -> None:
        """Buffer records; the oldest are dropped (and counted) beyond the pending limit."""
        if not records:
            return
        if not self.pending:
            self._oldest_at = self.clock()
        self.pending.extend(records)
        excess = len(self.pending) - self.settings.max_pending_records
        if excess > 0:
            del self.pending[:excess]
            _call(self.hooks.on_drop, excess)
            log.error("prediction log pending limit exceeded", extra={"dropped": excess})
        _call(self.hooks.on_pending, len(self.pending))

    def due(self) -> bool:
        """True when a flush should start now."""
        if not self.pending:
            return False
        now = self.clock()
        if now < self._not_before:
            return False
        return (
            len(self.pending) >= self.settings.flush_records
            or now - self._oldest_at >= self.settings.flush_seconds
        )

    def wait_seconds(self) -> float | None:
        """How long the writer may sleep before the next flush is due (None = no limit)."""
        if not self.pending:
            return None
        deadline = max(self._not_before, self._oldest_at + self.settings.flush_seconds)
        return max(0.0, deadline - self.clock())

    def flush(self) -> bool:
        """Upload all pending records; True when nothing is left pending.

        The flush stops at the first group that cannot be uploaded (the store is probably
        down); its records and all later ones stay pending and are tried at the next flush.
        """
        groups = self._groups()
        for key_part, records in groups:
            if not self._upload_group(key_part, records):
                now = self.clock()
                self._oldest_at = now
                self._not_before = now + self.settings.flush_seconds
                return False
            sent = {id(r) for r in records}
            self.pending = [r for r in self.pending if id(r) not in sent]
            _call(self.hooks.on_pending, len(self.pending))
        self._not_before = 0.0
        return True

    def _groups(self) -> list[tuple[tuple[str, str], list[dict[str, Any]]]]:
        """Pending records grouped by (pick-up date, model version), in arrival order."""
        order: list[tuple[str, str]] = []
        by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for record in self.pending:
            key = (str(record["inputs"]["pickup_datetime"])[:10], str(record["model_version"]))
            if key not in by_key:
                by_key[key] = []
                order.append(key)
            by_key[key].append(record)
        return [(key, by_key[key]) for key in order]

    def object_key(self, date: str, version: str) -> str:
        stamp = self.now().strftime("%Y%m%dT%H%M%S%fZ")
        prefix = self.settings.prefix.strip("/")
        name = f"{self.settings.writer_id}-{stamp}-{self.sequence:06d}.jsonl.gz"
        head = f"{prefix}/" if prefix else ""
        return f"{head}dt={date}/model_version={version}/{name}"

    def _upload_group(self, key_part: tuple[str, str], records: list[dict[str, Any]]) -> bool:
        key = self.object_key(*key_part)
        body = gzip.compress(
            "".join(json.dumps(r, default=str) + "\n" for r in records).encode("utf-8"), mtime=0
        )
        for attempt in range(UPLOAD_ATTEMPTS):
            try:
                if self._client is None:
                    factory = self.client_factory or (lambda: make_s3_client(self.settings))
                    self._client = factory()
                self._client.put_object(
                    Bucket=self.settings.bucket,
                    Key=key,
                    Body=body,
                    ContentType="application/x-ndjson",
                    ContentEncoding="gzip",
                )
            except Exception as exc:
                _call(self.hooks.on_upload_failure)
                log.warning(
                    "prediction log upload failed",
                    extra={
                        "bucket": self.settings.bucket,
                        "key": key,
                        "attempt": attempt + 1,
                        "error": type(exc).__name__,
                    },
                )
                if attempt + 1 < UPLOAD_ATTEMPTS:
                    self.sleep(UPLOAD_BACKOFF_S[min(attempt, len(UPLOAD_BACKOFF_S) - 1)])
                continue
            self.sequence += 1
            _call(self.hooks.on_written, len(records))
            _call(self.hooks.on_object)
            _call(self.hooks.on_flush, time.time())
            return True
        return False


class PredictionLogger:
    """Asynchronous JSON-lines writer for prediction records."""

    def __init__(
        self,
        sink: str,
        path: str | Path | None = None,
        *,
        queue_size: int = 10_000,
        on_drop: Callable[[int], None] | None = None,
        hooks: SinkHooks | None = None,
        s3: S3Settings | None = None,
        s3_batcher: S3Batcher | None = None,
        writer_id: str | None = None,
    ) -> None:
        if sink not in SINKS:
            raise ValueError(f"unknown prediction-log sink {sink!r}")
        if sink == "file" and not path:
            raise ValueError("the file sink needs a path")
        self.sink = sink
        self.path = Path(path) if sink == "file" and path else None
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=queue_size)
        user = hooks or SinkHooks()
        self._on_drop = on_drop or user.on_drop
        self._on_written = user.on_written
        # The hooks the sinks call: the logger counts first, then forwards to the metrics.
        self.hooks = SinkHooks(
            on_drop=self._drop,
            on_written=self._wrote,
            on_object=user.on_object,
            on_upload_failure=user.on_upload_failure,
            on_pending=user.on_pending,
            on_flush=user.on_flush,
        )
        self.batcher: S3Batcher | None = None
        if sink == "s3":
            self.batcher = s3_batcher or S3Batcher(s3 or S3Settings())
            self.batcher.hooks = self.hooks
            self.writer_id = self.batcher.settings.writer_id
        else:
            self.writer_id = writer_id or (s3.writer_id if s3 else "writer")
        self._stream: IO[str] | None = None
        self._thread: threading.Thread | None = None
        self.written = 0
        self.dropped = 0
        self._gave_up = False

    def start(self) -> None:
        """Open the sink and start the writer thread."""
        if self.batcher is not None:
            self._thread = threading.Thread(target=self._run_s3, name="prediction-log", daemon=True)
            self._thread.start()
            return
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._stream = self.path.open("a", encoding="utf-8")
        else:
            self._stream = sys.stdout
        self._thread = threading.Thread(target=self._run, name="prediction-log", daemon=True)
        self._thread.start()

    def log(self, records: Iterable[dict[str, Any]]) -> None:
        """Queue records without blocking; never raises (a lost record is counted)."""
        dropped = 0
        try:
            for record in records:
                try:
                    self._queue.put_nowait(record)
                except queue.Full:
                    dropped += 1
        except Exception as exc:
            dropped += 1
            log.error("prediction log record lost", extra={"error": repr(exc)})
        if dropped:
            self._drop(dropped)

    def close(self, timeout: float = 5.0) -> None:
        """Drain the queue, stop the writer and close a file sink.

        The ``s3`` sink makes a last flush; ``timeout`` bounds the wait for the writer, so a
        hanging object store cannot block the shutdown. When the writer has not finished by
        then, the records it has not uploaded (still pending in the batcher, including a group
        whose upload is in flight, plus those still queued) are counted as dropped and logged
        once. The count is an upper bound: a group whose upload is in flight at that moment
        may still complete before the process exits, and is then counted as written and as
        dropped.
        """
        if self._thread is None:
            return
        try:
            self._queue.put(_STOP, timeout=timeout)
        except queue.Full:
            log.warning("prediction log queue still full at shutdown")
        self._thread.join(timeout)
        if self._thread.is_alive() and self.batcher is not None:
            self._count_abandoned(timeout)
        if self.path is not None and self._stream is not None:
            self._stream.close()
        self._thread = None

    def _count_abandoned(self, timeout: float) -> None:
        """The writer did not finish in time: count what it will not upload, once."""
        self._gave_up = True
        queued = 0
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is not _STOP:
                queued += 1
        assert self.batcher is not None
        pending = len(self.batcher.pending)
        lost = pending + queued
        if lost:
            self._drop(lost)
        log.error(
            "prediction log records lost at shutdown",
            extra={
                "records": lost,
                "pending": pending,
                "queued": queued,
                "reason": f"the writer did not finish within {timeout:g} s "
                "(object store slow or unreachable)",
            },
        )

    def _drop(self, n: int) -> None:
        self.dropped += n
        _call(self._on_drop, n)

    def _wrote(self, n: int) -> None:
        self.written += n
        _call(self._on_written, n)

    def _run_s3(self) -> None:
        batcher = self.batcher
        assert batcher is not None
        stop = False
        while not stop:
            try:
                first = self._queue.get(timeout=batcher.wait_seconds())
            except queue.Empty:
                first = None
            items = [] if first is None else [first]
            while True:
                try:
                    items.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            stop = any(r is _STOP for r in items)
            try:
                batcher.add([r for r in items if r is not _STOP])
                if stop or batcher.due():
                    batcher.flush()
            except Exception as exc:  # never let the writer thread die
                log.error("prediction log flush failed", extra={"error": repr(exc)})
        if batcher.pending and not self._gave_up:  # close() has counted them already
            self._drop(len(batcher.pending))
            log.error(
                "prediction log records lost at shutdown", extra={"records": len(batcher.pending)}
            )
            batcher.pending = []

    def _run(self) -> None:
        stream = self._stream
        assert stream is not None
        while True:
            item = self._queue.get()
            batch = [item]
            while True:
                try:
                    batch.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            stop = any(r is _STOP for r in batch)
            records = [r for r in batch if r is not _STOP]
            try:
                lines = "".join(json.dumps(r, default=str) + "\n" for r in records)
                stream.write(lines)
                stream.flush()
                self._wrote(len(records))
                _call(self.hooks.on_flush, time.time())
            except Exception as exc:
                self._drop(len(records))
                log.error("prediction log write failed", extra={"error": repr(exc)})
            if stop:
                return
