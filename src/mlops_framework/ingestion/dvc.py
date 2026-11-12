"""Optional DVC versioning of ingested raw files (local store inside a DVC repository).

``dvc add`` records each raw file in a ``<file>.dvc`` pointer (committed to git) and copies
it into the DVC cache; ``dvc push`` uploads the cache to the default remote ``seaweedfs``
(``s3://dvc-store``). The remote's endpoint and credentials are never committed: set them in
``.dvc/config.local``, e.g.::

    dvc remote modify --local seaweedfs endpointurl http://localhost:8333
    dvc remote modify --local seaweedfs access_key_id <key>
    dvc remote modify --local seaweedfs secret_access_key <secret>

or through ``AWS_ENDPOINT_URL`` / ``AWS_ACCESS_KEY_ID`` / ``AWS_SECRET_ACCESS_KEY``.

DVC failures never remove an ingested file: they are returned as :class:`DvcOutcome.error`
for the caller to report.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import yaml

from mlops_framework.common.logging import get_logger

log = get_logger(__name__)

DEFAULT_REMOTE = "seaweedfs"
ENDPOINT_ENV = "AWS_ENDPOINT_URL"

Runner = Callable[[list[str], Path], subprocess.CompletedProcess[str]]


class DvcError(RuntimeError):
    """A DVC command failed."""


def run_dvc(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run ``python -m dvc <args>`` in ``cwd`` with the current interpreter."""
    return subprocess.run(
        [sys.executable, "-m", "dvc", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def _call(runner: Runner, args: list[str], cwd: Path) -> str:
    result = runner(args, cwd)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise DvcError(f"dvc {' '.join(args[:1])} failed (exit {result.returncode}): {detail}")
    return result.stdout


def find_dvc_root(path: str | Path) -> Path | None:
    """Nearest directory at or above ``path`` that contains a ``.dvc`` directory."""
    current = Path(path).resolve()
    for candidate in (current, *current.parents):
        if (candidate / ".dvc").is_dir():
            return candidate
    return None


def dvc_file(path: Path) -> Path:
    """Pointer file that ``dvc add`` writes next to ``path``."""
    return path.with_name(path.name + ".dvc")


def read_dvc_md5(pointer: Path) -> str:
    """MD5 of the single output recorded in a ``.dvc`` pointer file."""
    data = yaml.safe_load(pointer.read_text(encoding="utf-8"))
    outs = data.get("outs") if isinstance(data, dict) else None
    if not outs or "md5" not in outs[0]:
        raise DvcError(f"{pointer}: no output md5")
    return str(outs[0]["md5"])


def dvc_add(paths: Sequence[Path], repo_root: Path, runner: Runner = run_dvc) -> dict[Path, str]:
    """``dvc add`` the files in one call; return ``{path: md5}``."""
    if not paths:
        return {}
    rel = [Path(p).resolve().relative_to(repo_root.resolve()).as_posix() for p in paths]
    _call(runner, ["add", *rel], repo_root)
    return {Path(p): read_dvc_md5(dvc_file(Path(p).resolve())) for p in paths}


def remote_endpoint(
    repo_root: Path, remote: str = DEFAULT_REMOTE, runner: Runner = run_dvc
) -> str | None:
    """Endpoint URL of ``remote`` from the merged DVC config (incl. ``config.local``) or env."""
    result = runner(["config", f"remote.{remote}.endpointurl"], repo_root)
    value = result.stdout.strip() if result.returncode == 0 else ""
    return value or os.environ.get(ENDPOINT_ENV) or None


def endpoint_reachable(url: str, timeout_s: float = 3.0) -> bool:
    """Whether a TCP connection to the endpoint's host and port succeeds."""
    parsed = urlparse(url)
    if not parsed.hostname:
        return False
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((parsed.hostname, port), timeout=timeout_s):
            return True
    except OSError:
        return False


@dataclass
class DvcOutcome:
    """Result of :func:`track_files`."""

    md5: dict[str, str] = field(default_factory=dict)
    """``{file path: DVC md5}`` of the files added."""
    pushed: bool = False
    push_skipped: str | None = None
    """Why the push was not attempted (no endpoint configured, endpoint unreachable, ...)."""
    error: str | None = None
    """First DVC error; the ingested files are untouched in that case."""


def track_files(
    paths: Sequence[Path],
    repo_root: Path,
    *,
    push: bool = True,
    remote: str = DEFAULT_REMOTE,
    runner: Runner = run_dvc,
    reachable: Callable[[str], bool] = endpoint_reachable,
) -> DvcOutcome:
    """``dvc add`` the files, then ``dvc push`` them if the remote endpoint is reachable."""
    outcome = DvcOutcome()
    try:
        outcome.md5 = {str(p): md5 for p, md5 in dvc_add(paths, repo_root, runner).items()}
    except (DvcError, OSError, ValueError) as exc:
        outcome.error = str(exc)
        log.error("dvc add failed; the ingested files are kept: %s", exc)
        return outcome
    if not push or not paths:
        outcome.push_skipped = "push disabled" if not push else "nothing to push"
        return outcome
    endpoint = remote_endpoint(repo_root, remote, runner)
    if endpoint is None:
        outcome.push_skipped = f"no endpoint configured for remote '{remote}'"
    elif not reachable(endpoint):
        outcome.push_skipped = f"remote endpoint {endpoint} is not reachable"
    if outcome.push_skipped:
        log.warning("dvc push skipped: %s", outcome.push_skipped)
        return outcome
    pointers = [
        dvc_file(Path(p).resolve()).relative_to(repo_root.resolve()).as_posix() for p in paths
    ]
    try:
        _call(runner, ["push", "-r", remote, *pointers], repo_root)
        outcome.pushed = True
    except DvcError as exc:
        outcome.error = str(exc)
        log.error("dvc push failed; the ingested files are kept: %s", exc)
    return outcome
