"""Ingest monthly TLC files unchanged into the raw stage, with a content hash and metadata.

For month ``M`` of dataset ``green`` the raw stage holds::

    green/M/green_tripdata_M.parquet               the source bytes, unchanged
    green/M/ingest_meta.json                       sidecar metadata (:class:`RawMeta`)
    green/M/versions/<version>/green_tripdata_M.parquet   earlier versions, if the source changed

A download is written to a temporary file, checked (complete body, Parquet magic bytes and a
readable footer) and only then moved into the store, so a truncated or non-Parquet download
never replaces a good file. Re-ingesting a month whose stored bytes equal the source bytes is
a no-op (status ``unchanged``).
"""

from __future__ import annotations

import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict

from mlops_framework.common.hashing import sha256_file
from mlops_framework.common.logging import get_logger
from mlops_framework.common.months import Month, month_range
from mlops_framework.common.storage import DataStore, month_key, raw_filename, raw_key
from mlops_framework.ingestion.source import SourceObject, TransientSourceError, TripSource

log = get_logger(__name__)

META_FILENAME = "ingest_meta.json"
_PARQUET_MAGIC = b"PAR1"

IngestStatus = Literal["new", "updated", "unchanged", "repaired"]


class VersionEntry(BaseModel):
    """One stored version of a monthly source file."""

    model_config = ConfigDict(frozen=True)

    version: str
    sha256: str
    size_bytes: int
    row_count: int
    source_url: str
    etag: str | None = None
    last_modified: str | None = None
    ingested_at: str
    archived_key: str | None = None
    """Raw-stage key of the archived bytes (history entries only)."""
    dvc_md5: str | None = None
    """MD5 recorded by ``dvc add`` for this version, when DVC tracked it."""


class RawMeta(BaseModel):
    """Sidecar metadata of one ingested month."""

    model_config = ConfigDict(frozen=True)

    month: str
    dataset: str
    raw_key: str
    current: VersionEntry
    history: list[VersionEntry] = []


class IngestResult(BaseModel):
    """Outcome of :func:`ingest_month`."""

    model_config = ConfigDict(frozen=True)

    month: str
    status: IngestStatus
    raw_key: str
    path: str
    current: VersionEntry
    previous_version: str | None = None


def version_tag(sha256: str) -> str:
    """Version tag derived from the content hash, e.g. ``sha256-1a2b3c4d5e6f``."""
    return f"sha256-{sha256[:12]}"


def meta_key(month: str | Month, dataset: str = "green") -> str:
    """Raw-stage key of a month's sidecar metadata."""
    return month_key(month, META_FILENAME, dataset)


def archive_key(month: str | Month, version: str, dataset: str = "green") -> str:
    """Raw-stage key where an earlier version of the monthly file is kept."""
    return month_key(month, f"versions/{version}/{raw_filename(month, dataset)}", dataset)


def parquet_row_count(path: Path) -> int:
    """Row count from the Parquet footer; raises ``ValueError`` for a non-Parquet file."""
    size = path.stat().st_size
    if size < 2 * len(_PARQUET_MAGIC):
        raise ValueError(f"{path.name}: {size} bytes is too small for a Parquet file")
    with path.open("rb") as fh:
        head = fh.read(len(_PARQUET_MAGIC))
        fh.seek(-len(_PARQUET_MAGIC), 2)
        tail = fh.read(len(_PARQUET_MAGIC))
    if head != _PARQUET_MAGIC or tail != _PARQUET_MAGIC:
        raise ValueError(f"{path.name}: missing Parquet magic bytes (truncated or not Parquet)")
    try:
        return int(pq.ParquetFile(path).metadata.num_rows)
    except Exception as exc:  # pyarrow raises several error types for a bad footer
        raise ValueError(f"{path.name}: unreadable Parquet footer: {exc}") from exc


def _verify_download(path: Path, obj: SourceObject) -> None:
    actual = path.stat().st_size
    if obj.size is not None and actual != obj.size:
        raise TransientSourceError(f"{obj.url}: got {actual} bytes, expected {obj.size}")
    try:
        parquet_row_count(path)
    except ValueError as exc:
        raise TransientSourceError(f"{obj.url}: {exc}") from exc


def read_meta(store: DataStore, month: str | Month, dataset: str = "green") -> RawMeta | None:
    """Sidecar metadata of an ingested month, or ``None``."""
    key = meta_key(month, dataset)
    if not store.exists("raw", key):
        return None
    return RawMeta.model_validate(store.read_json("raw", key))


def write_meta(store: DataStore, meta: RawMeta) -> str:
    """Write a month's sidecar metadata; return its path."""
    return store.write_json(meta.model_dump(mode="json"), "raw", meta_key(meta.month, meta.dataset))


def is_ingested(store: DataStore, month: str | Month, dataset: str = "green") -> bool:
    """Whether a month has metadata and its raw file in the store."""
    return store.exists("raw", meta_key(month, dataset)) and store.exists(
        "raw", raw_key(month, dataset)
    )


def ingested_months(store: DataStore, dataset: str = "green") -> list[Month]:
    """Months with sidecar metadata in the raw stage, oldest first."""
    months = []
    for key in store.list_keys("raw", dataset):
        parts = key.split("/")
        if len(parts) == 3 and parts[2] == META_FILENAME:
            months.append(Month.parse(parts[1]))
    return sorted(months)


def pending_months(
    source: TripSource, store: DataStore, start: str | Month, end: str | Month
) -> list[Month]:
    """Months in ``[start, end]`` that the source publishes and the store does not hold."""
    return [
        m
        for m in month_range(start, end)
        if not is_ingested(store, m, source.dataset) and source.available(m)
    ]


def ingest_month(
    month: str | Month,
    source: TripSource,
    store: DataStore,
    *,
    now: datetime | None = None,
    work_dir: str | Path | None = None,
) -> IngestResult:
    """Download ``month`` from ``source`` and store it unchanged in the raw stage.

    Raises :class:`~mlops_framework.ingestion.source.SourceNotFound` if the month is not
    published and :class:`~mlops_framework.ingestion.source.SourceError` if the download
    still fails (or is not a valid Parquet file) after the retries. In every failure case the
    stored file and metadata are left as they were.
    """
    m = Month.parse(month)
    dataset = source.dataset
    key = raw_key(m, dataset)
    ingested_at = (now or datetime.now(UTC)).astimezone(UTC).isoformat(timespec="seconds")

    with tempfile.TemporaryDirectory(prefix="mlops-ingest-", dir=work_dir) as tmp:
        download = Path(tmp) / raw_filename(m, dataset)
        obj = source.download(m, download, verify=_verify_download)
        sha = sha256_file(download)
        entry = VersionEntry(
            version=version_tag(sha),
            sha256=sha,
            size_bytes=download.stat().st_size,
            row_count=parquet_row_count(download),
            source_url=obj.url,
            etag=obj.etag,
            last_modified=obj.last_modified,
            ingested_at=ingested_at,
        )

        meta = read_meta(store, m, dataset)
        stored_sha = store.sha256("raw", key) if store.exists("raw", key) else None

        if stored_sha == sha:
            if meta is not None and meta.current.sha256 == sha:
                log.info("%s unchanged (%s)", m, meta.current.version)
                return IngestResult(
                    month=str(m),
                    status="unchanged",
                    raw_key=key,
                    path=store.path("raw", key),
                    current=meta.current,
                )
            # The bytes are already stored but the metadata is missing or stale
            # (e.g. an earlier update interrupted between storing the bytes and writing the
            # metadata): rewrite the metadata only, keeping the previous version.
            history = list(meta.history) if meta is not None else []
            if meta is not None and meta.current.sha256 != sha:
                archived = archive_key(m, version_tag(meta.current.sha256), dataset)
                history.append(
                    meta.current.model_copy(
                        update={"archived_key": archived if store.exists("raw", archived) else None}
                    )
                )
            write_meta(
                store,
                RawMeta(month=str(m), dataset=dataset, raw_key=key, current=entry, history=history),
            )
            log.warning("%s: raw file present without matching metadata; metadata rewritten", m)
            return IngestResult(
                month=str(m),
                status="repaired",
                raw_key=key,
                path=store.path("raw", key),
                current=entry,
            )

        history = list(meta.history) if meta is not None else []
        previous_version: str | None = None
        if stored_sha is not None:
            previous_version = version_tag(stored_sha)
            archived = archive_key(m, previous_version, dataset)
            store.copy("raw", key, "raw", archived)
            if meta is not None and meta.current.sha256 == stored_sha:
                old = meta.current.model_copy(update={"archived_key": archived})
            else:
                # Bytes stored without matching metadata: describe them from the file.
                with store.open("raw", archived) as fh:
                    rows = int(pq.ParquetFile(fh).metadata.num_rows)
                old = VersionEntry(
                    version=previous_version,
                    sha256=stored_sha,
                    size_bytes=store.size("raw", archived),
                    row_count=rows,
                    source_url="unknown",
                    ingested_at="unknown",
                    archived_key=archived,
                )
            history.append(old)

        path = store.put_file(download, "raw", key)

    write_meta(
        store, RawMeta(month=str(m), dataset=dataset, raw_key=key, current=entry, history=history)
    )
    status: IngestStatus = "new" if previous_version is None else "updated"
    log.info("%s %s: %s (%d rows, %s)", m, status, entry.version, entry.row_count, path)
    return IngestResult(
        month=str(m),
        status=status,
        raw_key=key,
        path=path,
        current=entry,
        previous_version=previous_version,
    )


def record_dvc_md5(store: DataStore, month: str | Month, md5: str, dataset: str = "green") -> None:
    """Store the DVC md5 of the current version in the month's metadata."""
    meta = read_meta(store, month, dataset)
    if meta is None:
        raise FileNotFoundError(f"no ingest metadata for {month}")
    if meta.current.dvc_md5 == md5:
        return
    current = meta.current.model_copy(update={"dvc_md5": md5})
    write_meta(store, meta.model_copy(update={"current": current}))
