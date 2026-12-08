"""scripts/publish_mirror.py with a fake S3 client (offline)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from botocore.exceptions import ClientError

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def pm() -> ModuleType:
    path = REPO / "scripts" / "publish_mirror.py"
    spec = importlib.util.spec_from_file_location("_deploy_publish_mirror", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class FakeS3:
    """In-memory bucket: key -> (bytes, metadata); records every call."""

    def __init__(self) -> None:
        self.objects: dict[str, tuple[bytes, dict[str, str]]] = {}
        self.calls: list[tuple[str, str]] = []

    def head_object(self, **kwargs: Any) -> dict[str, Any]:
        assert kwargs["Bucket"] == "tlc-mirror"
        self.calls.append(("head", kwargs["Key"]))
        if kwargs["Key"] not in self.objects:
            raise ClientError({"Error": {"Code": "404", "Message": "Not Found"}}, "HeadObject")
        body, meta = self.objects[kwargs["Key"]]
        return {"ContentLength": len(body), "Metadata": dict(meta), "ETag": '"e"'}

    def upload_file(
        self,
        Filename: str,
        Bucket: str,
        Key: str,
        ExtraArgs: dict[str, Any],
    ) -> None:
        assert Bucket == "tlc-mirror"
        self.calls.append(("upload", Key))
        self.objects[Key] = (Path(Filename).read_bytes(), dict(ExtraArgs["Metadata"]))

    def delete_object(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("delete", kwargs["Key"]))
        self.objects.pop(kwargs["Key"], None)
        return {}


@pytest.fixture
def mirror(tmp_path: Path) -> Path:
    root = tmp_path / "tlc-mirror"
    (root / "trip-data").mkdir(parents=True)
    (root / "misc").mkdir()
    for month in ("2023-11", "2023-12", "2024-01"):
        (root / "trip-data" / f"green_tripdata_{month}.parquet").write_bytes(month.encode() * 10)
    (root / "misc" / "taxi_zone_lookup.csv").write_text("LocationID,Borough\n1,EWR\n", "utf-8")
    (root / "misc" / "taxi_zones.zip").write_bytes(b"PK\x03\x04zip")
    return root


def _run(pm: ModuleType, client: FakeS3, argv: list[str], capsys: Any) -> tuple[int, Any]:
    code = pm.main(argv, client=client)
    out = capsys.readouterr().out
    return code, json.loads(out) if out.strip() else None


def test_parse_months(pm: ModuleType) -> None:
    assert pm.parse_months("2023-11..2024-02") == ["2023-11", "2023-12", "2024-01", "2024-02"]
    assert pm.parse_months("2024-02, 2023-12,2024-02") == ["2023-12", "2024-02"]
    assert pm.parse_months("2023-12..2023-12,2024-03") == ["2023-12", "2024-03"]
    for bad in ("2023-13", "23-01", "2024-02..2024-01", "", "2024-1"):
        with pytest.raises(pm.PublishError):
            pm.parse_months(bad)


def test_publish_is_idempotent(pm: ModuleType, mirror: Path, capsys: Any) -> None:
    client = FakeS3()
    argv = ["--mirror", str(mirror), "--months", "2023-11..2023-12", "--misc"]
    code, first = _run(pm, client, argv, capsys)
    assert code == 0
    assert [r["status"] for r in first["published"]] == ["uploaded"] * 4
    assert sorted(client.objects) == [
        "misc/taxi_zone_lookup.csv",
        "misc/taxi_zones.zip",
        "trip-data/green_tripdata_2023-11.parquet",
        "trip-data/green_tripdata_2023-12.parquet",
    ]
    key = "trip-data/green_tripdata_2023-12.parquet"
    body, meta = client.objects[key]
    assert meta == {"sha256": hashlib.sha256(body).hexdigest()}
    assert first["uploaded_bytes"] == sum(len(b) for b, _ in client.objects.values())
    uploads = [c for c in client.calls if c[0] == "upload"]
    code, second = _run(pm, client, argv, capsys)
    assert code == 0
    assert [r["status"] for r in second["published"]] == ["unchanged"] * 4
    assert second["uploaded_bytes"] == 0
    assert [c for c in client.calls if c[0] == "upload"] == uploads  # nothing uploaded again


def test_changed_file_is_replaced(pm: ModuleType, mirror: Path, capsys: Any) -> None:
    client = FakeS3()
    argv = ["--mirror", str(mirror), "--months", "2024-01"]
    _run(pm, client, argv, capsys)
    (mirror / "trip-data" / "green_tripdata_2024-01.parquet").write_bytes(b"new content!")
    code, result = _run(pm, client, argv, capsys)
    assert code == 0
    (entry,) = result["published"]
    assert entry["status"] == "replaced"
    assert client.objects[entry["key"]][0] == b"new content!"


def test_object_without_sha_metadata_is_replaced(pm: ModuleType, mirror: Path, capsys: Any) -> None:
    client = FakeS3()
    data = (mirror / "trip-data" / "green_tripdata_2023-11.parquet").read_bytes()
    client.objects["trip-data/green_tripdata_2023-11.parquet"] = (data, {})  # same size, no sha
    code, result = _run(pm, client, ["--mirror", str(mirror), "--months", "2023-11"], capsys)
    assert code == 0
    assert result["published"][0]["status"] == "replaced"


def test_remove(pm: ModuleType, mirror: Path, capsys: Any) -> None:
    client = FakeS3()
    _run(pm, client, ["--mirror", str(mirror), "--months", "2023-11..2024-01"], capsys)
    code, result = _run(pm, client, ["--remove", "2024-01", "--remove", "2024-05"], capsys)
    assert code == 0
    assert result["removed"] == [
        {
            "month": "2024-01",
            "key": "trip-data/green_tripdata_2024-01.parquet",
            "status": "removed",
        },
        {
            "month": "2024-05",
            "key": "trip-data/green_tripdata_2024-05.parquet",
            "status": "absent",
        },
    ]
    assert "trip-data/green_tripdata_2024-01.parquet" not in client.objects
    assert "trip-data/green_tripdata_2023-12.parquet" in client.objects


def test_missing_file_uploads_nothing(pm: ModuleType, mirror: Path, capsys: Any) -> None:
    client = FakeS3()
    argv = ["--mirror", str(mirror), "--months", "2023-12..2024-02"]  # 2024-02 is missing
    code, out = _run(pm, client, argv, capsys)
    assert code == 2
    assert out is None
    assert client.calls == []


def test_publish_and_remove_same_month_is_refused(
    pm: ModuleType, mirror: Path, capsys: Any
) -> None:
    client = FakeS3()
    argv = ["--mirror", str(mirror), "--months", "2023-12", "--remove", "2023-12"]
    code, _ = _run(pm, client, argv, capsys)
    assert code == 2
    assert client.calls == []


def test_months_need_a_mirror_and_some_action(pm: ModuleType, capsys: Any) -> None:
    code, _ = _run(pm, FakeS3(), ["--months", "2023-12"], capsys)
    assert code == 2
    with pytest.raises(SystemExit):
        pm.parse_args([])


def test_missing_credentials_are_named(pm: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(pm.PublishError, match="S3_SECRET_ACCESS_KEY"):
        pm.make_client("http://127.0.0.1:1", {"S3_ACCESS_KEY_ID": "a"})
