from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from mlops_framework.common.months import Month
from mlops_framework.common.storage import DataStore, raw_key
from mlops_framework.ingestion.ingest import (
    archive_key,
    ingest_month,
    ingested_months,
    is_ingested,
    meta_key,
    parquet_row_count,
    pending_months,
    read_meta,
    record_dvc_md5,
    version_tag,
)
from mlops_framework.ingestion.source import SourceNotFound, TransientSourceError
from synth import make_raw_batch, write_raw_parquet

NOW = datetime(2026, 11, 12, 15, 30, tzinfo=UTC)
CDN = "https://cdn.example"


def mirror_file(mirror: Path, month: str) -> Path:
    return mirror / "trip-data" / f"green_tripdata_{month}.parquet"


def cdn_url(month: str) -> str:
    return f"{CDN}/trip-data/green_tripdata_{month}.parquet"


# --------------------------------------------------------------------------- happy path
def test_new_month_is_stored_unchanged_with_meta(make_source, mirror: Path, tmp_store) -> None:
    source_bytes = mirror_file(mirror, "2024-01").read_bytes()
    result = ingest_month("2024-01", make_source(str(mirror)), tmp_store, now=NOW)

    sha = hashlib.sha256(source_bytes).hexdigest()
    assert result.status == "new"
    assert result.raw_key == "green/2024-01/green_tripdata_2024-01.parquet"
    assert tmp_store.read_bytes("raw", result.raw_key) == source_bytes
    assert Path(result.path).read_bytes() == source_bytes

    meta = read_meta(tmp_store, "2024-01")
    assert meta is not None
    assert meta.month == "2024-01"
    assert meta.dataset == "green"
    assert meta.raw_key == result.raw_key
    assert meta.history == []
    current = meta.current
    assert current.sha256 == sha
    assert current.version == version_tag(sha) == f"sha256-{sha[:12]}"
    assert current.size_bytes == len(source_bytes)
    assert current.row_count == 300
    assert current.source_url.startswith(str(mirror))
    assert current.source_url.endswith("trip-data/green_tripdata_2024-01.parquet")
    assert current.ingested_at == "2026-11-12T15:30:00+00:00"
    assert current.etag is None
    assert current.dvc_md5 is None
    assert result.current == current


def test_http_headers_are_recorded(make_source, fake_transport, parquet_bytes, tmp_store) -> None:
    body = parquet_bytes("2024-01")
    transport = fake_transport({cdn_url("2024-01"): body})
    result = ingest_month("2024-01", make_source(CDN, transport), tmp_store, now=NOW)
    assert result.current.source_url == cdn_url("2024-01")
    assert result.current.etag == f'"{hashlib.md5(body).hexdigest()}"'
    assert result.current.last_modified == "Mon, 20 Mar 2023 20:46:53 GMT"


def test_works_on_memory_store(make_source, mirror: Path, memory_store: DataStore) -> None:
    result = ingest_month("2024-02", make_source(str(mirror)), memory_store, now=NOW)
    assert result.status == "new"
    assert memory_store.read_bytes("raw", raw_key("2024-02")) == (
        mirror_file(mirror, "2024-02").read_bytes()
    )
    assert read_meta(memory_store, "2024-02").current.row_count == 400


# --------------------------------------------------------------------------- idempotency
def test_second_run_is_a_no_op(make_source, mirror: Path, tmp_store) -> None:
    source = make_source(str(mirror))
    first = ingest_month("2024-01", source, tmp_store, now=NOW)
    keys_before = tmp_store.list_keys("raw")
    meta_before = tmp_store.read_bytes("raw", meta_key("2024-01"))

    second = ingest_month("2024-01", source, tmp_store, now=datetime(2027, 1, 1, tzinfo=UTC))

    assert second.status == "unchanged"
    assert second.current == first.current  # ingested_at of the stored version is kept
    assert tmp_store.list_keys("raw") == keys_before
    assert tmp_store.read_bytes("raw", meta_key("2024-01")) == meta_before


def test_changed_source_is_stored_as_new_version(make_source, mirror: Path, tmp_store) -> None:
    source = make_source(str(mirror))
    old_bytes = mirror_file(mirror, "2024-01").read_bytes()
    first = ingest_month("2024-01", source, tmp_store, now=NOW)

    write_raw_parquet(
        make_raw_batch("2024-01", n=350, seed=7), mirror_file(mirror, "2024-01"), "2023"
    )
    new_bytes = mirror_file(mirror, "2024-01").read_bytes()
    later = datetime(2026, 12, 1, tzinfo=UTC)
    second = ingest_month("2024-01", source, tmp_store, now=later)

    assert second.status == "updated"
    assert second.previous_version == first.current.version
    assert second.current.sha256 == hashlib.sha256(new_bytes).hexdigest()
    assert second.current.row_count == 350
    assert tmp_store.read_bytes("raw", raw_key("2024-01")) == new_bytes

    meta = read_meta(tmp_store, "2024-01")
    assert meta.current == second.current
    assert len(meta.history) == 1
    old = meta.history[0]
    assert old.version == first.current.version
    assert old.ingested_at == first.current.ingested_at
    assert old.archived_key == archive_key("2024-01", first.current.version)
    assert tmp_store.read_bytes("raw", old.archived_key) == old_bytes

    # A third run with the same content changes nothing.
    assert ingest_month("2024-01", source, tmp_store).status == "unchanged"
    assert len(read_meta(tmp_store, "2024-01").history) == 1


def test_missing_meta_is_repaired_without_rewriting_file(
    make_source, mirror: Path, tmp_store
) -> None:
    source = make_source(str(mirror))
    first = ingest_month("2024-01", source, tmp_store, now=NOW)
    tmp_store.delete("raw", meta_key("2024-01"))
    assert not is_ingested(tmp_store, "2024-01")

    second = ingest_month("2024-01", source, tmp_store, now=NOW)
    assert second.status == "repaired"
    assert read_meta(tmp_store, "2024-01").current.sha256 == first.current.sha256


def test_interrupted_update_keeps_the_previous_version(
    make_source, mirror: Path, tmp_store, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mlops_framework.ingestion import ingest as ingest_module

    source = make_source(str(mirror))
    first = ingest_month("2024-01", source, tmp_store, now=NOW)
    write_raw_parquet(
        make_raw_batch("2024-01", n=350, seed=7), mirror_file(mirror, "2024-01"), "2023"
    )
    real_write_meta = ingest_module.write_meta

    def interrupted(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt  # the process dies after the new bytes were stored

    monkeypatch.setattr(ingest_module, "write_meta", interrupted)
    with pytest.raises(KeyboardInterrupt):
        ingest_month("2024-01", source, tmp_store, now=NOW)
    monkeypatch.setattr(ingest_module, "write_meta", real_write_meta)

    third = ingest_month("2024-01", source, tmp_store, now=NOW)
    assert third.status == "repaired"
    meta = read_meta(tmp_store, "2024-01")
    assert meta.current.sha256 == third.current.sha256 != first.current.sha256
    assert len(meta.history) == 1
    old = meta.history[0]
    assert old.sha256 == first.current.sha256
    assert old.ingested_at == first.current.ingested_at
    assert old.archived_key == archive_key("2024-01", first.current.version)
    assert tmp_store.exists("raw", old.archived_key)


def test_stored_file_without_meta_is_archived_on_change(
    make_source, mirror: Path, tmp_store
) -> None:
    stale = make_raw_batch("2024-01", n=120, seed=9)
    stale_path = write_raw_parquet(stale, Path(tmp_store.path("raw", raw_key("2024-01"))), "2023")
    stale_sha = hashlib.sha256(stale_path.read_bytes()).hexdigest()

    result = ingest_month("2024-01", make_source(str(mirror)), tmp_store, now=NOW)
    assert result.status == "updated"
    old = read_meta(tmp_store, "2024-01").history[0]
    assert (old.sha256, old.row_count, old.source_url) == (stale_sha, 120, "unknown")


# --------------------------------------------------------------------------- bad downloads
def test_truncated_download_never_replaces_good_file(
    make_source, fake_transport, parquet_bytes, no_sleep, tmp_store
) -> None:
    good = parquet_bytes("2024-01")
    transport = fake_transport({cdn_url("2024-01"): good})
    source = make_source(CDN, transport)
    ingest_month("2024-01", source, tmp_store, now=NOW)
    meta_before = tmp_store.read_bytes("raw", meta_key("2024-01"))

    # The source now serves a changed file, but every download is cut short.
    changed = parquet_bytes("2024-01", n=500, seed=3)
    transport.files[cdn_url("2024-01")] = changed
    transport.failures[cdn_url("2024-01")] = [changed[: len(changed) // 2]] * 3

    with pytest.raises(TransientSourceError, match="Parquet"):
        ingest_month("2024-01", source, tmp_store, now=NOW)
    assert len(no_sleep) == 2
    assert tmp_store.read_bytes("raw", raw_key("2024-01")) == good
    assert tmp_store.read_bytes("raw", meta_key("2024-01")) == meta_before
    assert not any("tmp" in key for key in tmp_store.list_keys("raw"))


def test_truncated_download_recovered_by_retry(
    make_source, fake_transport, parquet_bytes, tmp_store
) -> None:
    body = parquet_bytes("2024-01")
    transport = fake_transport({cdn_url("2024-01"): body})
    transport.failures[cdn_url("2024-01")] = [body[:-10]]
    result = ingest_month("2024-01", make_source(CDN, transport), tmp_store, now=NOW)
    assert result.status == "new"
    assert tmp_store.read_bytes("raw", raw_key("2024-01")) == body
    assert len(transport.fetch_calls) == 2


def test_non_parquet_download_is_rejected(make_source, fake_transport, tmp_store) -> None:
    transport = fake_transport({cdn_url("2024-01"): b"<html>Access Denied</html>"})
    with pytest.raises(TransientSourceError, match="magic"):
        ingest_month("2024-01", make_source(CDN, transport, attempts=1), tmp_store)
    assert tmp_store.list_keys("raw") == []


def test_size_mismatch_is_rejected(make_source, fake_transport, parquet_bytes, tmp_store) -> None:
    body = parquet_bytes("2024-01")

    class Lying(fake_transport):
        def fetch(self, url, sink, timeout):
            obj = super().fetch(url, sink, timeout)
            return obj.__class__(url=url, size=obj.size + 1)

    source = make_source(CDN, Lying({cdn_url("2024-01"): body}), attempts=1)
    with pytest.raises(TransientSourceError, match="expected"):
        ingest_month("2024-01", source, tmp_store)
    assert tmp_store.list_keys("raw") == []


def test_missing_month_raises_and_stores_nothing(make_source, mirror: Path, tmp_store) -> None:
    with pytest.raises(SourceNotFound):
        ingest_month("2024-03", make_source(str(mirror)), tmp_store)
    assert tmp_store.list_keys("raw") == []


def test_parquet_row_count(tmp_path: Path) -> None:
    path = write_raw_parquet(make_raw_batch("2024-01", n=123), tmp_path / "a.parquet", "2023")
    assert parquet_row_count(path) == 123 == pq.ParquetFile(path).metadata.num_rows
    tiny = tmp_path / "tiny"
    tiny.write_bytes(b"PAR1")
    with pytest.raises(ValueError, match="too small"):
        parquet_row_count(tiny)
    fake = tmp_path / "fake"
    fake.write_bytes(b"PAR1" + b"\0" * 20 + b"PAR1")
    with pytest.raises(ValueError, match="footer"):
        parquet_row_count(fake)


# --------------------------------------------------------------------------- listing
def test_pending_and_ingested_months(make_source, mirror: Path, tmp_store) -> None:
    source = make_source(str(mirror))
    assert ingested_months(tmp_store) == []
    assert pending_months(source, tmp_store, "2023-12", "2024-03") == [
        Month(2024, 1),
        Month(2024, 2),
    ]
    ingest_month("2024-01", source, tmp_store)
    assert ingested_months(tmp_store) == [Month(2024, 1)]
    assert pending_months(source, tmp_store, "2023-12", "2024-03") == [Month(2024, 2)]


def test_archived_versions_are_not_listed_as_months(make_source, mirror: Path, tmp_store) -> None:
    source = make_source(str(mirror))
    ingest_month("2024-01", source, tmp_store)
    write_raw_parquet(
        make_raw_batch("2024-01", n=50, seed=4), mirror_file(mirror, "2024-01"), "2023"
    )
    ingest_month("2024-01", source, tmp_store)
    assert ingested_months(tmp_store) == [Month(2024, 1)]


def test_record_dvc_md5(make_source, mirror: Path, tmp_store) -> None:
    ingest_month("2024-01", make_source(str(mirror)), tmp_store)
    record_dvc_md5(tmp_store, "2024-01", "0" * 32)
    assert read_meta(tmp_store, "2024-01").current.dvc_md5 == "0" * 32
    with pytest.raises(FileNotFoundError):
        record_dvc_md5(tmp_store, "2024-02", "1" * 32)
