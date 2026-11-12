"""Prediction log: one JSON line per predicted trip, written by a background thread.

Request handlers only put records on a bounded in-memory queue (``put_nowait``), so logging
never blocks a request and can never fail it: when the queue is full or the sink raises, the
record is dropped and counted in ``model_api_prediction_log_dropped_total``. The writer
thread serialises and writes the records to stdout or to an append-only file and flushes
after each drained burst. On shutdown the queue is drained before the sink is closed.
"""

from __future__ import annotations

import json
import queue
import sys
import threading
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import IO, Any

from model_api.logging_setup import get_logger

log = get_logger(__name__)
_STOP = object()


class PredictionLogger:
    """Asynchronous JSON-lines writer for prediction records."""

    def __init__(
        self,
        sink: str,
        path: str | Path | None = None,
        *,
        queue_size: int = 10_000,
        on_drop: Callable[[int], None] | None = None,
    ) -> None:
        if sink not in ("stdout", "file"):
            raise ValueError(f"unknown prediction-log sink {sink!r}")
        if sink == "file" and not path:
            raise ValueError("the file sink needs a path")
        self.sink = sink
        self.path = Path(path) if sink == "file" and path else None
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=queue_size)
        self._on_drop = on_drop
        self._stream: IO[str] | None = None
        self._thread: threading.Thread | None = None
        self.written = 0
        self.dropped = 0

    def start(self) -> None:
        """Open the sink and start the writer thread."""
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
        """Drain the queue, stop the writer and close a file sink."""
        if self._thread is None:
            return
        try:
            self._queue.put(_STOP, timeout=timeout)
        except queue.Full:
            log.warning("prediction log queue still full at shutdown")
        self._thread.join(timeout)
        if self.path is not None and self._stream is not None:
            self._stream.close()
        self._thread = None

    def _drop(self, n: int) -> None:
        self.dropped += n
        if self._on_drop is not None:
            self._on_drop(n)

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
                self.written += len(records)
            except Exception as exc:
                self._drop(len(records))
                log.error("prediction log write failed", extra={"error": repr(exc)})
            if stop:
                return
