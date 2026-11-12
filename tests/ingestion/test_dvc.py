from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import pytest

from mlops_framework.ingestion.dvc import (
    DvcError,
    dvc_add,
    dvc_file,
    endpoint_reachable,
    find_dvc_root,
    read_dvc_md5,
    remote_endpoint,
    run_dvc,
    track_files,
)


class FakeDvc:
    """Records DVC commands; ``add`` writes pointer files like the real tool."""

    def __init__(self, endpoint: str = "", fail: str | None = None) -> None:
        self.endpoint = endpoint
        self.fail = fail
        self.calls: list[list[str]] = []

    def __call__(self, args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
        self.calls.append(args)
        if args[0] == self.fail:
            return subprocess.CompletedProcess(args, 1, "", f"ERROR: {self.fail} broke")
        if args[0] == "add":
            for rel in args[1:]:
                path = cwd / rel
                md5 = hashlib.md5(path.read_bytes()).hexdigest()
                dvc_file(path).write_text(
                    f"outs:\n- md5: {md5}\n  size: {path.stat().st_size}\n  hash: md5\n"
                    f"  path: {path.name}\n",
                    encoding="utf-8",
                )
        if args[0] == "config":
            return subprocess.CompletedProcess(args, 0 if self.endpoint else 1, self.endpoint, "")
        return subprocess.CompletedProcess(args, 0, "", "")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo with space"
    (root / ".dvc").mkdir(parents=True)
    raw = root / "data" / "raw" / "green" / "2024-01"
    raw.mkdir(parents=True)
    (raw / "green_tripdata_2024-01.parquet").write_bytes(b"jan")
    return root


def raw_file(repo: Path) -> Path:
    return repo / "data" / "raw" / "green" / "2024-01" / "green_tripdata_2024-01.parquet"


def test_find_dvc_root(repo: Path, tmp_path: Path) -> None:
    assert find_dvc_root(raw_file(repo).parent) == repo.resolve()
    assert find_dvc_root(repo) == repo.resolve()
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    assert find_dvc_root(outside) is None


def test_read_dvc_md5(tmp_path: Path) -> None:
    pointer = tmp_path / "x.dvc"
    pointer.write_text("outs:\n- md5: abc\n  path: x\n", encoding="utf-8")
    assert read_dvc_md5(pointer) == "abc"
    pointer.write_text("outs: []\n", encoding="utf-8")
    with pytest.raises(DvcError):
        read_dvc_md5(pointer)


def test_add_uses_paths_relative_to_repo(repo: Path) -> None:
    fake = FakeDvc()
    result = dvc_add([raw_file(repo)], repo, runner=fake)
    assert fake.calls == [["add", "data/raw/green/2024-01/green_tripdata_2024-01.parquet"]]
    assert result == {raw_file(repo): hashlib.md5(b"jan").hexdigest()}


def test_track_skips_push_without_endpoint(repo: Path, monkeypatch) -> None:
    monkeypatch.delenv("AWS_ENDPOINT_URL", raising=False)
    fake = FakeDvc()
    outcome = track_files([raw_file(repo)], repo, runner=fake)
    assert outcome.md5 == {str(raw_file(repo)): hashlib.md5(b"jan").hexdigest()}
    assert not outcome.pushed
    assert outcome.push_skipped == "no endpoint configured for remote 'seaweedfs'"
    assert outcome.error is None
    assert [c[0] for c in fake.calls] == ["add", "config"]


def test_track_skips_push_when_unreachable(repo: Path) -> None:
    fake = FakeDvc(endpoint="http://localhost:8333")
    outcome = track_files([raw_file(repo)], repo, runner=fake, reachable=lambda url: False)
    assert outcome.push_skipped == "remote endpoint http://localhost:8333 is not reachable"
    assert not outcome.pushed


def test_endpoint_from_env(repo: Path, monkeypatch) -> None:
    monkeypatch.setenv("AWS_ENDPOINT_URL", "http://seaweed:8333")
    assert remote_endpoint(repo, runner=FakeDvc()) == "http://seaweed:8333"
    assert remote_endpoint(repo, runner=FakeDvc("http://cfg:1")) == "http://cfg:1"


def test_track_pushes_when_reachable(repo: Path) -> None:
    fake = FakeDvc(endpoint="http://localhost:8333")
    outcome = track_files([raw_file(repo)], repo, runner=fake, reachable=lambda url: True)
    assert outcome.pushed
    assert fake.calls[-1] == [
        "push",
        "-r",
        "seaweedfs",
        "data/raw/green/2024-01/green_tripdata_2024-01.parquet.dvc",
    ]


@pytest.mark.parametrize("failing", ["add", "push"])
def test_dvc_failure_keeps_file_and_reports(repo: Path, failing: str) -> None:
    fake = FakeDvc(endpoint="http://localhost:8333", fail=failing)
    outcome = track_files([raw_file(repo)], repo, runner=fake, reachable=lambda url: True)
    assert outcome.error is not None
    assert f"{failing} broke" in outcome.error
    assert not outcome.pushed
    assert raw_file(repo).read_bytes() == b"jan"


def test_file_outside_repo_is_an_error(repo: Path, tmp_path: Path) -> None:
    other = tmp_path / "other.parquet"
    other.write_bytes(b"x")
    outcome = track_files([other], repo, runner=FakeDvc())
    assert outcome.error is not None
    assert outcome.md5 == {}


def test_nothing_to_track(repo: Path) -> None:
    fake = FakeDvc()
    outcome = track_files([], repo, runner=fake)
    assert outcome.md5 == {}
    assert fake.calls == []


def test_endpoint_reachable_rejects_bad_url() -> None:
    assert not endpoint_reachable("not a url")
    # Port 9 (discard) on localhost is closed on CI and developer machines.
    assert not endpoint_reachable("http://127.0.0.1:9", timeout_s=0.5)


def test_real_dvc_add_in_temporary_repo(tmp_path: Path) -> None:
    """End-to-end with the installed DVC (offline, ``--no-scm``)."""
    pytest.importorskip("dvc")
    root = tmp_path / "dvc repo"
    root.mkdir()
    init = run_dvc(["init", "--no-scm", "-q"], root)
    assert init.returncode == 0, init.stderr
    target = root / "data" / "raw" / "f.parquet"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"PAR1 synthetic PAR1")
    outcome = track_files([target], root, push=False)
    assert outcome.error is None
    assert outcome.md5 == {str(target): hashlib.md5(target.read_bytes()).hexdigest()}
    assert outcome.push_skipped == "push disabled"
    assert target.read_bytes() == b"PAR1 synthetic PAR1"
