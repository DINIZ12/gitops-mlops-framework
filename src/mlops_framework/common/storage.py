"""fsspec-based data store with one location per pipeline stage.

Layout: a stage maps to ``<root>/<stage>`` on a local (or in-memory) filesystem and to the
stage's bucket on S3. Inside a stage, monthly objects live under
``<dataset>/<YYYY-MM>/<file>``, e.g. the raw January 2023 file is
``raw/green/2023-01/green_tripdata_2023-01.parquet``.
"""

from __future__ import annotations

import io
import json
import os
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any, BinaryIO

import fsspec
import pandas as pd
from fsspec.spec import AbstractFileSystem

from mlops_framework.common.config import STAGES, Stage, StorageSettings
from mlops_framework.common.hashing import sha256_stream
from mlops_framework.common.months import Month

DEFAULT_DATASET = "green"
_ATOMIC_PROTOCOLS = {"file", "local", "memory"}
_LOCAL_PROTOCOLS = {"file", "local"}


def raw_filename(month: str | Month, dataset: str = DEFAULT_DATASET) -> str:
    """TLC file name of a monthly batch, e.g. ``green_tripdata_2023-01.parquet``."""
    return f"{dataset}_tripdata_{Month.parse(month)}.parquet"


def month_key(month: str | Month, filename: str, dataset: str = DEFAULT_DATASET) -> str:
    """Key of a per-month object inside a stage: ``<dataset>/<YYYY-MM>/<filename>``."""
    return f"{dataset}/{Month.parse(month)}/{filename}"


def raw_key(month: str | Month, dataset: str = DEFAULT_DATASET) -> str:
    """Key of the unchanged monthly source file inside a stage."""
    return month_key(month, raw_filename(month, dataset), dataset)


class DataStore:
    """Read/write pipeline data by ``(stage, key)`` on any fsspec filesystem."""

    def __init__(
        self,
        fs: AbstractFileSystem,
        stage_roots: Mapping[Stage, str],
        *,
        description: str = "",
    ) -> None:
        missing = set(STAGES) - set(stage_roots)
        if missing:
            raise ValueError(f"stage roots missing for {sorted(missing)}")
        self.fs = fs
        self.stage_roots: dict[Stage, str] = {s: stage_roots[s].rstrip("/") for s in STAGES}
        self.description = description

    # ---------------------------------------------------------------- construction
    @classmethod
    def local(cls, root: str | Path = "data") -> DataStore:
        """Store under a local directory (created lazily on write)."""
        base = Path(root).resolve().as_posix()
        fs = fsspec.filesystem("file")
        return cls(fs, {s: f"{base}/{s}" for s in STAGES}, description=f"local:{base}")

    @classmethod
    def memory(cls, root: str = "/mlops") -> DataStore:
        """In-process store on fsspec's memory filesystem (tests)."""
        base = "/" + root.strip("/")
        fs = fsspec.filesystem("memory")
        return cls(fs, {s: f"{base}/{s}" for s in STAGES}, description=f"memory:{base}")

    @classmethod
    def s3(
        cls,
        buckets: Mapping[Stage, str],
        *,
        endpoint_url: str | None = None,
        region: str | None = None,
        key: str | None = None,
        secret: str | None = None,
    ) -> DataStore:
        """Store on S3 (or an S3-compatible gateway), one bucket per stage.

        Missing credentials fall back to the standard AWS environment/credential chain.
        """
        client_kwargs: dict[str, Any] = {}
        if endpoint_url:
            client_kwargs["endpoint_url"] = endpoint_url
        if region:
            client_kwargs["region_name"] = region
        fs = fsspec.filesystem("s3", key=key, secret=secret, client_kwargs=client_kwargs)
        return cls(fs, dict(buckets), description=f"s3:{endpoint_url or 'aws'}")

    @classmethod
    def from_settings(cls, settings: StorageSettings) -> DataStore:
        """Build the store described by ``storage`` settings (after env overrides)."""
        if settings.kind == "local":
            return cls.local(settings.root)
        s3 = settings.s3
        return cls.s3(
            {s: s3.buckets.for_stage(s) for s in STAGES},
            endpoint_url=s3.endpoint_url,
            region=s3.region,
            key=s3.access_key_id.get_secret_value() if s3.access_key_id else None,
            secret=s3.secret_access_key.get_secret_value() if s3.secret_access_key else None,
        )

    def __repr__(self) -> str:
        return f"DataStore({self.description or self.stage_roots})"

    # ---------------------------------------------------------------- paths
    def path(self, stage: Stage, key: str = "") -> str:
        """Full filesystem path of ``key`` inside ``stage``."""
        if stage not in self.stage_roots:
            raise ValueError(f"unknown stage {stage!r}; expected one of {STAGES}")
        key = key.strip("/")
        if ".." in key.split("/"):
            raise ValueError(f"key must not contain '..': {key!r}")
        root = self.stage_roots[stage]
        return f"{root}/{key}" if key else root

    # ---------------------------------------------------------------- basic operations
    def exists(self, stage: Stage, key: str) -> bool:
        """Whether the object exists."""
        return bool(self.fs.exists(self.path(stage, key)))

    def list_keys(self, stage: Stage, prefix: str = "") -> list[str]:
        """Keys of all files under ``prefix`` in ``stage`` (sorted, relative to the stage)."""
        base = self.path(stage, prefix)
        if not self.fs.exists(base):
            return []
        root = self._strip_protocol(self.stage_roots[stage])
        files = self.fs.find(base)
        return sorted(self._strip_protocol(f)[len(root) :].lstrip("/") for f in files)

    def delete(self, stage: Stage, key: str) -> None:
        """Remove an object if it exists."""
        path = self.path(stage, key)
        if self.fs.exists(path):
            self.fs.rm(path)

    def read_bytes(self, stage: Stage, key: str) -> bytes:
        """Whole object as bytes."""
        return self.fs.cat_file(self.path(stage, key))

    def write_bytes(self, stage: Stage, key: str, data: bytes) -> str:
        """Write ``data`` through a temporary file; return the full path.

        On the local file system the temporary file atomically replaces the object
        (``os.replace``). The in-memory file system (tests) removes the old object first.
        """
        return self._write(stage, key, lambda fh: fh.write(data))

    def open(self, stage: Stage, key: str, mode: str = "rb") -> Any:
        """Open an object as a file-like (``rb``/``wb``)."""
        path = self.path(stage, key)
        if "w" in mode:
            self._makedirs_for(path)
        return self.fs.open(path, mode)

    def copy(self, src_stage: Stage, src_key: str, dst_stage: Stage, dst_key: str) -> str:
        """Copy an object between stages/keys on the same filesystem; return the target path."""
        src, dst = self.path(src_stage, src_key), self.path(dst_stage, dst_key)
        self._makedirs_for(dst)
        self.fs.copy(src, dst)
        return dst

    def put_file(self, local_path: str | Path, stage: Stage, key: str) -> str:
        """Upload a local file unchanged; return the target path."""
        with Path(local_path).open("rb") as fh:
            return self._write(stage, key, lambda out: _copy_stream(fh, out))

    def get_file(self, stage: Stage, key: str, local_path: str | Path) -> Path:
        """Download an object to a local file."""
        target = Path(local_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with self.fs.open(self.path(stage, key), "rb") as src, target.open("wb") as dst:
            _copy_stream(src, dst)
        return target

    def sha256(self, stage: Stage, key: str) -> str:
        """SHA-256 hex digest of an object, streamed."""
        with self.fs.open(self.path(stage, key), "rb") as fh:
            return sha256_stream(fh)

    def size(self, stage: Stage, key: str) -> int:
        """Size of an object in bytes."""
        return int(self.fs.size(self.path(stage, key)))

    # ---------------------------------------------------------------- typed helpers
    def read_parquet(
        self, stage: Stage, key: str, columns: list[str] | None = None
    ) -> pd.DataFrame:
        """Read a Parquet object into a DataFrame."""
        with self.fs.open(self.path(stage, key), "rb") as fh:
            return pd.read_parquet(fh, columns=columns)

    def write_parquet(self, df: pd.DataFrame, stage: Stage, key: str) -> str:
        """Write a DataFrame as Parquet (no index); return the full path."""
        buffer = io.BytesIO()
        df.to_parquet(buffer, index=False)
        return self.write_bytes(stage, key, buffer.getvalue())

    def read_json(self, stage: Stage, key: str) -> Any:
        """Read a JSON object."""
        return json.loads(self.read_bytes(stage, key).decode("utf-8"))

    def write_json(self, obj: Any, stage: Stage, key: str) -> str:
        """Write ``obj`` as indented UTF-8 JSON; return the full path."""
        text = json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n"
        return self.write_bytes(stage, key, text.encode("utf-8"))

    # ---------------------------------------------------------------- internals
    def _strip_protocol(self, path: str) -> str:
        return str(self.fs._strip_protocol(path)).rstrip("/")

    def _protocols(self) -> set[str]:
        protocol = self.fs.protocol
        return {protocol} if isinstance(protocol, str) else set(protocol)

    def _makedirs_for(self, path: str) -> None:
        if self._protocols() & _ATOMIC_PROTOCOLS:
            parent = path.rsplit("/", 1)[0]
            self.fs.makedirs(parent, exist_ok=True)

    def _write(self, stage: Stage, key: str, writer: Any) -> str:
        path = self.path(stage, key)
        self._makedirs_for(path)
        if self._protocols() & _ATOMIC_PROTOCOLS:
            tmp = f"{path}.tmp-{uuid.uuid4().hex}"
            try:
                with self.fs.open(tmp, "wb") as fh:
                    writer(fh)
                if self._protocols() & _LOCAL_PROTOCOLS:
                    # Atomic on the local file system: the old object stays in place until
                    # the new one replaces it, and survives a failed replace.
                    os.replace(self._strip_protocol(tmp), self._strip_protocol(path))
                else:
                    # The in-memory file system has no atomic replace.
                    if self.fs.exists(path):
                        self.fs.rm(path)
                    self.fs.mv(tmp, path)
            finally:
                if self.fs.exists(tmp):
                    self.fs.rm(tmp)
        else:
            with self.fs.open(path, "wb") as fh:
                writer(fh)
        return path


def _copy_stream(src: BinaryIO, dst: BinaryIO, chunk_size: int = 1 << 20) -> None:
    while chunk := src.read(chunk_size):
        dst.write(chunk)
