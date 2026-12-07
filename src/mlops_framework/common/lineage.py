"""Code and environment lineage: git commit, dirty flag and the ``uv.lock`` hash."""

from __future__ import annotations

import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from mlops_framework.common.hashing import sha256_bytes, sha256_file

UNKNOWN = "unknown"
GIT_COMMIT_ENV = "MLOPS_GIT_COMMIT"
_REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class GitInfo:
    """Commit of the working tree and whether it has uncommitted changes."""

    commit: str
    dirty: bool | None

    def as_tags(self) -> dict[str, str]:
        """MLflow-style string tags ``git_commit`` and ``git_dirty``."""
        return {
            "git_commit": self.commit,
            "git_dirty": UNKNOWN if self.dirty is None else str(self.dirty).lower(),
        }

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def git_info(cwd: str | Path | None = None) -> GitInfo:
    """Current commit and dirty flag.

    Outside a repository, without git, or before the first commit the commit is
    ``"unknown"`` (or ``$MLOPS_GIT_COMMIT`` if set, e.g. baked into a container image) and
    the dirty flag is ``None``.
    """
    directory = Path(cwd) if cwd is not None else _REPO_ROOT
    commit = _git(["rev-parse", "--verify", "HEAD"], directory)
    if not commit:
        return GitInfo(commit=os.environ.get(GIT_COMMIT_ENV) or UNKNOWN, dirty=None)
    status = _git(["status", "--porcelain", "--untracked-files=no"], directory)
    return GitInfo(commit=commit, dirty=None if status is None else bool(status))


def lock_hash(lock_path: str | Path | None = None) -> str:
    """SHA-256 of ``uv.lock`` (``"unknown"`` if the file is absent)."""
    path = Path(lock_path) if lock_path is not None else _REPO_ROOT / "uv.lock"
    return sha256_file(path) if path.is_file() else UNKNOWN


def model_text_sha256(source: str | bytes | Path) -> str:
    """SHA-256 of a saved model text (``booster.txt``) with normalised line endings.

    CRLF and lone CR become LF before hashing. LightGBM on Windows writes the final
    ``pandas_categorical`` line with CRLF and on Linux with LF, so the raw bytes of the same
    model differ by platform; this hash does not. A ``str`` is hashed as UTF-8 text, a ``Path``
    is read as a file. The stored artefact is never changed. This is the only function that
    hashes a model file: the ``booster_sha256`` fields of the training summary and of the
    reproducibility report use it.
    """
    if isinstance(source, Path):
        data = source.read_bytes()
    elif isinstance(source, str):
        data = source.encode("utf-8")
    else:
        data = source
    return sha256_bytes(data.replace(b"\r\n", b"\n").replace(b"\r", b"\n"))
