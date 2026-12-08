"""DVC with object storage (decision D17): ``dvc add`` in a temporary workspace without Git."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mlops_framework.cli import app
from mlops_framework.common.storage import DataStore, raw_key
from mlops_framework.ingestion import dvc as dvc_module
from mlops_framework.ingestion.dvc import (
    DVC_STORE_URL,
    S3Remote,
    normalise_pointer,
    parse_pointer,
    pointer_key,
    track_object_store,
)
from mlops_framework.ingestion.ingest import read_meta

ROOT = Path(__file__).resolve().parents[2]
REMOTE = S3Remote(
    endpoint_url="http://seaweedfs.mlops-core.svc:8333",
    region="us-east-1",
    access_key_id="AKIAFAKEKEYID",
    secret_access_key="fake-secret-value",
)


class FakeDvc:
    """Records DVC commands in a workspace; ``add`` writes CRLF pointers like DVC on Windows."""

    def __init__(self, fail: str | None = None) -> None:
        self.fail = fail
        self.calls: list[list[str]] = []
        self.workspaces: list[Path] = []
        self.configs: list[str] = []

    def __call__(self, args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
        self.calls.append(args)
        self.workspaces.append(cwd)
        if args[0] == self.fail:
            return subprocess.CompletedProcess(args, 1, "", f"ERROR: {self.fail} broke")
        if args[0] == "init":
            assert "--no-scm" in args
            (cwd / ".dvc").mkdir()
            (cwd / ".dvc" / "config").write_text("[core]\n    no_scm = True\n", encoding="utf-8")
        if args[0] == "add":
            for rel in args[1:]:
                path = cwd / rel
                md5 = hashlib.md5(path.read_bytes()).hexdigest()
                text = (
                    f"outs:\r\n- md5: {md5}\r\n  size: {path.stat().st_size}\r\n"
                    f"  hash: md5\r\n  path: {path.name}\r\n"
                )
                (cwd / (rel + ".dvc")).write_bytes(text.encode())
        if args[0] == "push":
            self.configs.append((cwd / ".dvc" / "config").read_text(encoding="utf-8"))
        return subprocess.CompletedProcess(args, 0, "", "")


@pytest.fixture
def s3_like_store(memory_store: DataStore, parquet_bytes: Callable[..., bytes]) -> DataStore:
    for month in ("2024-01", "2024-02"):
        memory_store.write_bytes("raw", raw_key(month), parquet_bytes(month, n=200))
    return memory_store


def test_remote_config_and_environment() -> None:
    config = REMOTE.config_text()
    assert "no_scm = True" in config
    assert f"url = {DVC_STORE_URL}" in config
    assert "endpointurl = http://seaweedfs.mlops-core.svc:8333" in config
    assert "analytics = false" in config
    assert "fake-secret-value" not in config
    assert "AKIAFAKEKEYID" not in config
    env = REMOTE.environment()
    assert env["AWS_ACCESS_KEY_ID"] == "AKIAFAKEKEYID"
    assert env["AWS_SECRET_ACCESS_KEY"] == "fake-secret-value"
    assert env["DVC_NO_ANALYTICS"] == "1"
    assert "fake-secret-value" not in repr(REMOTE)
    assert S3Remote().environment() == {"DVC_NO_ANALYTICS": "1"}
    assert "endpointurl" not in S3Remote().config_text()


def test_track_object_store_adds_pushes_and_stores_lf_pointers(
    s3_like_store: DataStore, tmp_path: Path
) -> None:
    fake = FakeDvc()
    outcome = track_object_store(
        s3_like_store, ["2024-01", "2024-02"], REMOTE, runner=fake, work_dir=tmp_path
    )
    assert outcome.error is None
    assert outcome.pushed is True
    assert [c[0] for c in fake.calls] == ["init", "add", "push"]
    assert fake.calls[2] == [
        "push",
        "-r",
        "seaweedfs",
        "green_tripdata_2024-01.parquet.dvc",
        "green_tripdata_2024-02.parquet.dvc",
    ]
    assert "endpointurl" in fake.configs[0]
    assert "fake-secret-value" not in fake.configs[0]
    for month in ("2024-01", "2024-02"):
        data = s3_like_store.read_bytes("raw", raw_key(month))
        key = pointer_key(month)
        assert key == f"green/{month}/green_tripdata_{month}.parquet.dvc"
        assert outcome.pointers[month] == key
        pointer = s3_like_store.read_bytes("raw", key)
        assert b"\r" not in pointer
        assert (
            pointer
            == (
                f"outs:\n- md5: {hashlib.md5(data).hexdigest()}\n  size: {len(data)}\n"
                f"  hash: md5\n  path: green_tripdata_{month}.parquet\n"
            ).encode()
        )
        assert parse_pointer(pointer) == (outcome.md5[month], len(data))
    assert not fake.workspaces[0].exists()  # temporary workspace removed
    assert not [p for p in tmp_path.iterdir() if p.name.startswith("mlops-dvc-")]


def test_push_failure_stores_no_pointer(s3_like_store: DataStore) -> None:
    outcome = track_object_store(s3_like_store, ["2024-01"], REMOTE, runner=FakeDvc("push"))
    assert outcome.error is not None
    assert "push broke" in outcome.error
    assert outcome.pushed is False
    assert outcome.pointers == {}
    assert not s3_like_store.exists("raw", pointer_key("2024-01"))
    assert s3_like_store.exists("raw", raw_key("2024-01"))  # the ingested file stays


@pytest.mark.parametrize("step", ["init", "add"])
def test_init_or_add_failure_is_reported(s3_like_store: DataStore, step: str) -> None:
    outcome = track_object_store(s3_like_store, ["2024-01"], REMOTE, runner=FakeDvc(step))
    assert outcome.error is not None
    assert f"{step} broke" in outcome.error
    assert outcome.md5 == {}
    assert outcome.pointers == {}


def test_missing_raw_object_is_reported(s3_like_store: DataStore) -> None:
    outcome = track_object_store(s3_like_store, ["2025-05"], REMOTE, runner=FakeDvc())
    assert outcome.error is not None
    assert outcome.pointers == {}


def test_no_push_and_nothing_to_do(s3_like_store: DataStore) -> None:
    outcome = track_object_store(s3_like_store, ["2024-01"], REMOTE, push=False, runner=FakeDvc())
    assert outcome.push_skipped == "push disabled"
    assert outcome.pushed is False
    assert outcome.pointers == {"2024-01": pointer_key("2024-01")}
    empty = track_object_store(s3_like_store, [], REMOTE, runner=FakeDvc())
    assert empty.push_skipped == "nothing to push"
    assert empty.md5 == {}


def test_normalise_and_parse_pointer() -> None:
    assert normalise_pointer(b"a\r\nb\n") == b"a\nb\n"
    assert parse_pointer(b"outs:\n- md5: abc\n  path: x\n") == ("abc", None)
    for bad in (b"outs: []\n", b"\xff\xfe", b"key: [unclosed\n"):
        with pytest.raises(dvc_module.DvcError):
            parse_pointer(bad)


def test_runner_with_env_passes_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen.update(kwargs, cmd=cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(dvc_module.subprocess, "run", fake_run)
    run = dvc_module.dvc_runner_with_env({"AWS_ACCESS_KEY_ID": "k"})
    run(["version"], Path("."))
    assert seen["cmd"][1:] == ["-m", "dvc", "version"]  # type: ignore[index]
    assert seen["env"]["AWS_ACCESS_KEY_ID"] == "k"  # type: ignore[index]
    assert seen["env"]["PATH"] == os.environ["PATH"]  # type: ignore[index]


def test_ingest_command_on_s3_store(
    mirror: Path, memory_store: DataStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLOPS_STORAGE_KIND", "s3")
    monkeypatch.setenv("MLOPS_S3_ACCESS_KEY_ID", "AKIAFAKEKEYID")
    monkeypatch.setenv("MLOPS_S3_SECRET_ACCESS_KEY", "fake-secret-value")
    monkeypatch.setattr(DataStore, "from_settings", classmethod(lambda cls, s: memory_store))
    fake = FakeDvc()
    envs: list[dict[str, str]] = []

    def runner_with_env(env: dict[str, str]) -> FakeDvc:
        envs.append(env)
        return fake

    monkeypatch.setattr(dvc_module, "dvc_runner_with_env", runner_with_env)
    args = ["ingestion", "ingest", "--month", "2024-01", "--source", str(mirror), "--json"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    doc = json.loads(result.stdout)
    assert doc["dvc"]["mode"] == "object-store"
    assert doc["dvc"]["pointers"] == 1
    month = doc["months"][0]
    assert month["dvc_pointer"] == pointer_key("2024-01")
    meta = read_meta(memory_store, "2024-01")
    assert meta is not None
    assert meta.current.dvc_md5 == month["dvc_md5"]
    assert envs[0]["AWS_SECRET_ACCESS_KEY"] == "fake-secret-value"
    assert "fake-secret-value" not in result.output
    first_pointer = memory_store.read_bytes("raw", pointer_key("2024-01"))

    # re-ingesting the unchanged file runs no DVC command and keeps the same pointer
    calls = len(fake.calls)
    again = json.loads(CliRunner().invoke(app, args).stdout)
    assert again["months"][0]["status"] == "unchanged"
    assert again["dvc"]["added"] == 0
    assert len(fake.calls) == calls
    assert memory_store.read_bytes("raw", pointer_key("2024-01")) == first_pointer

    # a lost pointer is made again, byte-identical
    memory_store.delete("raw", pointer_key("2024-01"))
    third = json.loads(CliRunner().invoke(app, args).stdout)
    assert third["dvc"]["pointers"] == 1
    assert memory_store.read_bytes("raw", pointer_key("2024-01")) == first_pointer

    # a DVC failure is reported with exit code 1; the ingested file stays
    memory_store.delete("raw", pointer_key("2024-01"))
    fake.fail = "push"
    failed = CliRunner().invoke(app, args)
    assert failed.exit_code == 1
    assert "push broke" in json.loads(failed.stdout)["dvc"]["error"]
    assert memory_store.exists("raw", raw_key("2024-01"))


def _real_dvc_pointer(store: DataStore, month: str, tmp_path: Path) -> bytes:
    remote = S3Remote(endpoint_url="http://127.0.0.1:9", region="us-east-1")
    outcome = track_object_store(store, [month], remote, push=False, work_dir=tmp_path)
    assert outcome.error is None, outcome.error
    return store.read_bytes("raw", pointer_key(month))


def test_real_dvc_pointer_format_on_a_synthetic_file(
    memory_store: DataStore, parquet_bytes: Callable[..., bytes], tmp_path: Path
) -> None:
    """Runs the installed DVC (offline: no push, analytics off) on a synthetic file."""
    data = parquet_bytes("2024-03", n=150)
    memory_store.write_bytes("raw", raw_key("2024-03"), data)
    pointer = _real_dvc_pointer(memory_store, "2024-03", tmp_path)
    assert (
        pointer
        == (
            f"outs:\n- md5: {hashlib.md5(data).hexdigest()}\n  size: {len(data)}\n"
            "  hash: md5\n  path: green_tripdata_2024-03.parquet\n"
        ).encode()
    )
    # an unchanged file gives the same pointer
    assert _real_dvc_pointer(memory_store, "2024-03", tmp_path) == pointer


@pytest.mark.integration
def test_object_store_pointer_matches_committed_pointer(
    tlc_mirror: Path, memory_store: DataStore, tmp_path: Path
) -> None:
    """Real TLC file of 2023-12: the pointer equals the one committed by the host flow."""
    source = tlc_mirror / "trip-data" / "green_tripdata_2023-12.parquet"
    memory_store.put_file(source, "raw", raw_key("2023-12"))
    pointer = _real_dvc_pointer(memory_store, "2023-12", tmp_path)
    committed = (ROOT / "data/raw/green/2023-12/green_tripdata_2023-12.parquet.dvc").read_bytes()
    assert b"md5: d7df327688000f2d098dee038bc3fb67" in pointer
    assert pointer == committed
