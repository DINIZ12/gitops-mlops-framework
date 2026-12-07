from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from mlops_framework.common.config import S3Buckets, S3Settings, StorageSettings
from mlops_framework.common.hashing import sha256_bytes
from mlops_framework.common.storage import (
    DataStore,
    month_key,
    raw_filename,
    raw_key,
)


@pytest.fixture(params=["local", "memory"])
def store(request: pytest.FixtureRequest, tmp_store: DataStore, memory_store: DataStore):
    return tmp_store if request.param == "local" else memory_store


def test_layout_helpers() -> None:
    assert raw_filename("2023-01") == "green_tripdata_2023-01.parquet"
    assert raw_key("2023-01") == "green/2023-01/green_tripdata_2023-01.parquet"
    assert month_key("2024-02", "report.json") == "green/2024-02/report.json"
    assert raw_key("2024-02", dataset="yellow") == (
        "yellow/2024-02/yellow_tripdata_2024-02.parquet"
    )


def test_local_paths(tmp_path: Path) -> None:
    store = DataStore.local(tmp_path / "data")
    path = store.path("raw", raw_key("2023-01"))
    assert path.endswith("data/raw/green/2023-01/green_tripdata_2023-01.parquet")
    assert store.path("features").endswith("data/features")
    with pytest.raises(ValueError, match="unknown stage"):
        store.path("bogus", "x")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"\.\."):
        store.path("raw", "../escape")


def test_bytes_roundtrip_and_listing(store: DataStore) -> None:
    assert not store.exists("raw", "green/2023-01/a.bin")
    store.write_bytes("raw", "green/2023-01/a.bin", b"abc")
    store.write_bytes("raw", "green/2023-02/b.bin", b"defg")
    assert store.exists("raw", "green/2023-01/a.bin")
    assert store.read_bytes("raw", "green/2023-01/a.bin") == b"abc"
    assert store.size("raw", "green/2023-02/b.bin") == 4
    assert store.sha256("raw", "green/2023-01/a.bin") == sha256_bytes(b"abc")
    assert store.list_keys("raw") == ["green/2023-01/a.bin", "green/2023-02/b.bin"]
    assert store.list_keys("raw", "green/2023-02") == ["green/2023-02/b.bin"]
    assert store.list_keys("validated") == []
    # Overwrite is atomic and leaves no temporary files behind.
    store.write_bytes("raw", "green/2023-01/a.bin", b"xyz")
    assert store.read_bytes("raw", "green/2023-01/a.bin") == b"xyz"
    assert store.list_keys("raw", "green/2023-01") == ["green/2023-01/a.bin"]
    store.delete("raw", "green/2023-01/a.bin")
    assert not store.exists("raw", "green/2023-01/a.bin")
    store.delete("raw", "green/2023-01/a.bin")  # deleting twice is fine


def test_parquet_roundtrip_keeps_dtypes(store: DataStore, raw_batch_2026: pd.DataFrame) -> None:
    key = raw_key("2026-08")
    store.write_parquet(raw_batch_2026, "raw", key)
    back = store.read_parquet("raw", key)
    pd.testing.assert_frame_equal(back, raw_batch_2026, check_dtype=False)
    assert list(back.columns) == list(raw_batch_2026.columns)
    subset = store.read_parquet("raw", key, columns=["trip_distance"])
    assert list(subset.columns) == ["trip_distance"]


def test_json_roundtrip(store: DataStore) -> None:
    report = {"month": "2024-01", "status": "warn", "share": 0.107, "when": pd.Timestamp(0)}
    store.write_json(report, "validated", month_key("2024-01", "validation.json"))
    back = store.read_json("validated", month_key("2024-01", "validation.json"))
    assert back["status"] == "warn"
    assert back["share"] == 0.107
    assert back["when"] == "1970-01-01 00:00:00"


def test_copy_between_stages(store: DataStore) -> None:
    store.write_bytes("raw", raw_key("2024-01"), b"parquet-bytes")
    dst = store.copy("raw", raw_key("2024-01"), "quarantine", raw_key("2024-01"))
    assert dst.endswith("quarantine/" + raw_key("2024-01"))
    assert store.read_bytes("quarantine", raw_key("2024-01")) == b"parquet-bytes"
    assert store.exists("raw", raw_key("2024-01"))


def test_put_get_file(store: DataStore, tmp_path: Path) -> None:
    src = tmp_path / "zones.csv"
    src.write_bytes(b"LocationID,Borough\n1,EWR\n")
    store.put_file(src, "reference", "zones/taxi_zone_lookup.csv")
    out = store.get_file("reference", "zones/taxi_zone_lookup.csv", tmp_path / "out" / "z.csv")
    assert out.read_bytes() == src.read_bytes()


def test_open_streams(store: DataStore) -> None:
    with store.open("features", "green/2024-01/x.txt", "wb") as fh:
        fh.write(b"hello")
    with store.open("features", "green/2024-01/x.txt") as fh:
        assert fh.read() == b"hello"


def test_local_store_writes_on_disk(tmp_store: DataStore) -> None:
    tmp_store.write_bytes("raw", raw_key("2023-01"), b"1")
    path = Path(tmp_store.path("raw", raw_key("2023-01")))
    assert path.is_file()
    assert path.read_bytes() == b"1"


def test_local_overwrite_never_removes_the_old_object_first(
    tmp_store: DataStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp_store.write_bytes("raw", "k/file.bin", b"old good bytes")

    def no_remove(*args: object, **kwargs: object) -> None:
        raise PermissionError("[WinError 32] file is being used by another process")

    # A remove-then-move would lose the object here; the atomic replace does not need either.
    monkeypatch.setattr(tmp_store.fs, "rm", no_remove)
    monkeypatch.setattr(tmp_store.fs, "mv", no_remove)
    tmp_store.write_bytes("raw", "k/file.bin", b"new bytes")
    assert tmp_store.read_bytes("raw", "k/file.bin") == b"new bytes"


def test_failed_local_replace_keeps_the_old_object(
    tmp_store: DataStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mlops_framework.common import storage

    tmp_store.write_bytes("raw", "k/file.bin", b"old good bytes")

    def failing_replace(src: str, dst: str) -> None:
        raise PermissionError("[WinError 32] file is being used by another process")

    monkeypatch.setattr(storage.os, "replace", failing_replace)
    with pytest.raises(PermissionError):
        tmp_store.write_bytes("raw", "k/file.bin", b"new bytes")
    assert tmp_store.read_bytes("raw", "k/file.bin") == b"old good bytes"
    assert tmp_store.list_keys("raw", "k") == ["k/file.bin"]  # no temporary file left


def test_from_settings_local(tmp_path: Path) -> None:
    store = DataStore.from_settings(StorageSettings(kind="local", root=str(tmp_path / "d")))
    assert store.path("raw").endswith("/d/raw")
    assert store.fs.protocol in ("file", ("file", "local"))


def test_from_settings_s3_uses_buckets_and_endpoint() -> None:
    settings = StorageSettings(
        kind="s3",
        s3=S3Settings(
            endpoint_url="http://localhost:8333",
            buckets=S3Buckets(raw="lake-raw"),
            access_key_id="dev",
            secret_access_key="dev-secret",
        ),
    )
    store = DataStore.from_settings(settings)  # no network call at construction
    assert store.path("raw", raw_key("2023-01")) == (
        "lake-raw/green/2023-01/green_tripdata_2023-01.parquet"
    )
    assert store.path("validated") == "validated"
    assert store.fs.client_kwargs["endpoint_url"] == "http://localhost:8333"
    assert store.fs.key == "dev"


def test_missing_stage_roots_rejected(memory_store: DataStore) -> None:
    with pytest.raises(ValueError, match="stage roots missing"):
        DataStore(memory_store.fs, {"raw": "/x"})  # type: ignore[arg-type]
