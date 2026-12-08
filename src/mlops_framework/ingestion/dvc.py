"""Optional DVC versioning of ingested raw files.

Two flows: a local store inside the DVC repository (:func:`track_files`, below), and an S3
store (:func:`track_object_store`): there the raw objects are ``dvc add``-ed in a temporary
workspace without Git, pushed to ``s3://dvc-store`` and the pointer files are stored next to
the raw objects, from where ``mlops ingestion publish-pointer`` brings them into Git.

Local flow:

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
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse

import yaml

from mlops_framework.common.logging import get_logger

if TYPE_CHECKING:
    from mlops_framework.common.storage import DataStore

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


def parse_pointer(data: bytes) -> tuple[str, int | None]:
    """MD5 and size of the single output of a ``.dvc`` pointer given as bytes."""
    try:
        parsed = yaml.safe_load(data.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise DvcError(f"pointer is not valid YAML: {type(exc).__name__}") from None
    outs = parsed.get("outs") if isinstance(parsed, dict) else None
    if not outs or not isinstance(outs[0], dict) or "md5" not in outs[0]:
        raise DvcError("pointer has no output md5")
    size = outs[0].get("size")
    return str(outs[0]["md5"]), size if isinstance(size, int) else None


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


# --------------------------------------------------------------------------- object store
#: DVC remote of the object store (bucket ``dvc-store``, M3 brief section 3.1).
DVC_STORE_URL = "s3://dvc-store"


@dataclass(frozen=True)
class S3Remote:
    """The DVC remote on the S3 gateway; credentials go to DVC through its environment only."""

    endpoint_url: str | None = None
    region: str | None = None
    access_key_id: str | None = field(default=None, repr=False)
    secret_access_key: str | None = field(default=None, repr=False)
    url: str = DVC_STORE_URL
    name: str = DEFAULT_REMOTE

    def config_text(self) -> str:
        """``.dvc/config`` of the temporary workspace (no credentials in it)."""
        lines = [
            "[core]",
            "    no_scm = True",
            f"    remote = {self.name}",
            "    analytics = false",
            f"['remote \"{self.name}\"']",
            f"    url = {self.url}",
        ]
        if self.endpoint_url:
            lines.append(f"    endpointurl = {self.endpoint_url}")
        if self.region:
            lines.append(f"    region = {self.region}")
        return "\n".join(lines) + "\n"

    def environment(self) -> dict[str, str]:
        """Environment of the DVC processes: the S3 credentials, no analytics."""
        env = {"DVC_NO_ANALYTICS": "1"}
        if self.access_key_id:
            env["AWS_ACCESS_KEY_ID"] = self.access_key_id
        if self.secret_access_key:
            env["AWS_SECRET_ACCESS_KEY"] = self.secret_access_key
        return env


def dvc_runner_with_env(extra_env: dict[str, str]) -> Runner:
    """A :data:`Runner` like :func:`run_dvc` whose processes also get ``extra_env``."""

    def run(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "dvc", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, **extra_env},
        )

    return run


def normalise_pointer(data: bytes) -> bytes:
    """Pointer bytes with LF line endings, as Git stores them (``.gitattributes``: eol=lf).

    ``dvc add`` writes the platform's line ending (CRLF on Windows, LF in the Linux image).
    """
    return data.replace(b"\r\n", b"\n")


def pointer_key(month: str, dataset: str = "green") -> str:
    """Raw-stage key of a month's DVC pointer, next to the raw object."""
    from mlops_framework.common.storage import month_key, raw_filename

    return month_key(month, raw_filename(month, dataset) + ".dvc", dataset)


@dataclass
class ObjectStoreOutcome(DvcOutcome):
    """Result of :func:`track_object_store`; ``md5`` and ``pointers`` are keyed by month."""

    pointers: dict[str, str] = field(default_factory=dict)
    """``{month: raw-stage key of the stored pointer}``."""


def track_object_store(
    store: DataStore,
    months: Sequence[str],
    remote: S3Remote,
    *,
    dataset: str = "green",
    push: bool = True,
    runner: Runner | None = None,
    work_dir: str | Path | None = None,
) -> ObjectStoreOutcome:
    """DVC-track raw objects of an S3 store in a temporary workspace without Git.

    For each month the raw object is copied into a fresh ``dvc init --no-scm`` workspace and
    ``dvc add``-ed; the files are pushed to ``remote`` (``s3://dvc-store``); then each pointer
    (LF line endings) is stored in the raw stage as ``green/<month>/<file>.parquet.dvc``. A
    pointer is stored only after a successful push (or when the push is disabled), so a
    pointer never names data that is missing from the remote. A DVC failure is returned in
    :attr:`DvcOutcome.error`; the ingested objects are left as they are.
    """
    from mlops_framework.common.storage import raw_filename, raw_key

    outcome = ObjectStoreOutcome()
    if not months:
        outcome.push_skipped = "nothing to push"
        return outcome
    run = runner or dvc_runner_with_env(remote.environment())
    with tempfile.TemporaryDirectory(prefix="mlops-dvc-", dir=work_dir) as tmp:
        workspace = Path(tmp)
        try:
            _call(run, ["init", "--no-scm", "-q"], workspace)
            (workspace / ".dvc" / "config").write_text(
                remote.config_text(), encoding="utf-8", newline="\n"
            )
            files = {}
            for month in months:
                target = workspace / raw_filename(month, dataset)
                store.get_file("raw", raw_key(month, dataset), target)
                files[month] = target
            added = dvc_add(list(files.values()), workspace, run)
        except (DvcError, OSError, ValueError) as exc:
            outcome.error = str(exc)
            log.error("dvc add failed; the ingested files are kept: %s", exc)
            return outcome
        outcome.md5 = {month: added[path] for month, path in files.items()}
        if push:
            try:
                _call(
                    run,
                    ["push", "-r", remote.name, *(dvc_file(p).name for p in files.values())],
                    workspace,
                )
                outcome.pushed = True
            except DvcError as exc:
                outcome.error = str(exc)
                log.error("dvc push failed; no pointer stored, files kept: %s", exc)
                return outcome
        else:
            outcome.push_skipped = "push disabled"
        for month, path in files.items():
            key = pointer_key(month, dataset)
            store.write_bytes("raw", key, normalise_pointer(dvc_file(path).read_bytes()))
            outcome.pointers[month] = key
    return outcome
