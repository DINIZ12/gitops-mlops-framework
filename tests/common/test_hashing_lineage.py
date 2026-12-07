from __future__ import annotations

import hashlib
import io
import shutil
import subprocess
from pathlib import Path

import pytest

from mlops_framework.common.hashing import sha256_bytes, sha256_file, sha256_stream
from mlops_framework.common.lineage import (
    UNKNOWN,
    GitInfo,
    git_info,
    lock_hash,
    model_text_sha256,
)

EMPTY_SHA = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def test_model_text_hash_ignores_line_endings_but_not_content(tmp_path: Path) -> None:
    """The Windows (CRLF) and Linux (LF) versions of one model text have one hash."""
    lf = 'tree=0\nsplit_gain=1.5\n\npandas_categorical:[["a", "b"]]\n'
    crlf = lf.replace("\n", "\r\n")
    lone_cr = lf.replace("\n", "\r")
    only_last_line_crlf = lf[:-1] + "\r\n"  # what the Windows host writes
    expected = model_text_sha256(lf)
    assert expected == hashlib.sha256(lf.encode()).hexdigest()
    assert model_text_sha256(crlf) == model_text_sha256(lone_cr) == expected
    assert model_text_sha256(only_last_line_crlf) == expected
    assert model_text_sha256(crlf.encode()) == expected
    path = tmp_path / "booster.txt"
    path.write_bytes(crlf.encode())
    assert model_text_sha256(path) == expected
    assert sha256_file(path) != expected  # the raw bytes do differ
    assert model_text_sha256(lf.replace("1.5", "1.6")) != expected


def test_sha256_variants_agree(tmp_path: Path) -> None:
    data = b"green taxi" * 100_000
    expected = hashlib.sha256(data).hexdigest()
    path = tmp_path / "blob.bin"
    path.write_bytes(data)
    assert sha256_bytes(data) == expected
    assert sha256_stream(io.BytesIO(data), chunk_size=4096) == expected
    assert sha256_file(path) == expected
    assert sha256_bytes(b"") == EMPTY_SHA


def test_lock_hash(tmp_path: Path) -> None:
    lock = tmp_path / "uv.lock"
    lock.write_bytes(b"version = 1\n")
    assert lock_hash(lock) == sha256_bytes(b"version = 1\n")
    assert lock_hash(tmp_path / "missing.lock") == UNKNOWN
    # The real repository lock file exists and hashes to a hex digest.
    assert len(lock_hash()) == 64


def test_git_info_outside_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    info = git_info(tmp_path)
    assert info == GitInfo(commit=UNKNOWN, dirty=None)
    assert info.as_tags() == {"git_commit": UNKNOWN, "git_dirty": UNKNOWN}


def test_git_info_env_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    monkeypatch.setenv("MLOPS_GIT_COMMIT", "abc123")
    assert git_info(tmp_path).commit == "abc123"


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_git_info_in_fresh_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    # Before the first commit there is no HEAD: degrade gracefully.
    assert git_info(tmp_path).commit == UNKNOWN
    (tmp_path / "a.txt").write_text("1", encoding="utf-8")
    git("add", "a.txt")
    git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "init")
    clean = git_info(tmp_path)
    assert len(clean.commit) == 40
    assert clean.dirty is False
    assert clean.as_tags()["git_dirty"] == "false"
    (tmp_path / "a.txt").write_text("2", encoding="utf-8")
    assert git_info(tmp_path).dirty is True
