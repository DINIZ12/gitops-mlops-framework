"""Publish files of a local TLC mirror to the bucket "tlc-mirror" of the kind cluster.

Tests, drills and the replay read the TLC data inside the cluster from
``http://seaweedfs.mlops-core.svc.cluster.local:8333/tlc-mirror/<path>`` (anonymous GET/HEAD;
brief D15). A month becomes "available" there when its file is uploaded with this script. The
bucket keeps the TLC layout of the local mirror folder::

    trip-data/green_tripdata_YYYY-MM.parquet
    misc/taxi_zone_lookup.csv
    misc/taxi_zones.zip

Uploads go through the object store's host port (``http://127.0.0.1:18333``) with the
full-access key of ``deploy/.env`` (``S3_ACCESS_KEY_ID`` / ``S3_SECRET_ACCESS_KEY``). Each
object carries the sha256 of its file as user metadata (``x-amz-meta-sha256``); a file whose
object already has the same size and sha256 is not uploaded again, so the script is idempotent.
One JSON document goes to stdout, progress to stderr.

Usage (repository root)::

    uv run python scripts/publish_mirror.py --mirror ../tlc-mirror --months 2023-09..2023-12 --misc
    uv run python scripts/publish_mirror.py --mirror ../tlc-mirror --months 2024-01,2024-02
    uv run python scripts/publish_mirror.py --remove 2024-02
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = REPO_ROOT / "deploy" / ".env"
BUCKET = "tlc-mirror"
ENDPOINT = "http://127.0.0.1:18333"
MISC_FILES = ("misc/taxi_zone_lookup.csv", "misc/taxi_zones.zip")
SHA_META = "sha256"
_MONTH = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])$")


class S3Like(Protocol):
    """The part of a boto3 S3 client this script uses (a fake one in the tests)."""

    def head_object(self, **kwargs: Any) -> dict[str, Any]: ...

    def upload_file(
        self, Filename: str, Bucket: str, Key: str, ExtraArgs: dict[str, Any]
    ) -> None: ...

    def delete_object(self, **kwargs: Any) -> dict[str, Any]: ...


class PublishError(RuntimeError):
    """Bad arguments or a missing local file; nothing was uploaded."""


# --------------------------------------------------------------------------- pure helpers
def parse_months(spec: str) -> list[str]:
    """``2023-09..2023-12`` (inclusive range) or ``2023-09,2023-11`` -> sorted unique months."""
    months: set[str] = set()
    for part in (p.strip() for p in spec.split(",")):
        if not part:
            continue
        if ".." in part:
            start, _, end = part.partition("..")
            first, last = _month(start.strip()), _month(end.strip())
            if first > last:
                raise PublishError(f"empty month range {part!r}")
            year, month = first
            while (year, month) <= last:
                months.add(f"{year:04d}-{month:02d}")
                year, month = (year + 1, 1) if month == 12 else (year, month + 1)
        else:
            year, month = _month(part)
            months.add(f"{year:04d}-{month:02d}")
    if not months:
        raise PublishError(f"no month in {spec!r}")
    return sorted(months)


def _month(text: str) -> tuple[int, int]:
    match = _MONTH.fullmatch(text)
    if not match:
        raise PublishError(f"not a month YYYY-MM: {text!r}")
    return int(match[1]), int(match[2])


def month_key(month: str) -> str:
    """Object key (= path in the mirror) of a month's green trip file."""
    _month(month)
    return f"trip-data/green_tripdata_{month}.parquet"


def plan(mirror: Path | None, months: Sequence[str], misc: bool) -> list[tuple[str, Path]]:
    """``(key, local file)`` pairs to publish; every file must exist."""
    keys = [month_key(m) for m in months] + (list(MISC_FILES) if misc else [])
    if keys and mirror is None:
        raise PublishError("--mirror is required for --months and --misc")
    pairs = [(key, Path(mirror or ".") / key) for key in keys]
    missing = [str(path) for _, path in pairs if not path.is_file()]
    if missing:
        raise PublishError(f"not in the mirror: {', '.join(missing)}")
    return pairs


def file_sha256(path: Path) -> str:
    """sha256 of a file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def remote_state(client: S3Like, key: str) -> dict[str, Any] | None:
    """Size and recorded sha256 of an object, or None if it does not exist."""
    from botocore.exceptions import ClientError

    try:
        head = client.head_object(Bucket=BUCKET, Key=key)
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise
    return {
        "size": head.get("ContentLength"),
        "sha256": (head.get("Metadata") or {}).get(SHA_META),
        "etag": head.get("ETag"),
    }


# --------------------------------------------------------------------------- actions
def publish(client: S3Like, pairs: Sequence[tuple[str, Path]]) -> list[dict[str, Any]]:
    """Upload each file unless the object already has the same size and sha256."""
    results = []
    for key, path in pairs:
        size, sha = path.stat().st_size, file_sha256(path)
        before = remote_state(client, key)
        if before and before["size"] == size and before["sha256"] == sha:
            status = "unchanged"
        else:
            client.upload_file(
                Filename=str(path), Bucket=BUCKET, Key=key, ExtraArgs={"Metadata": {SHA_META: sha}}
            )
            status = "uploaded" if before is None else "replaced"
        log(f"{status:9} {key} ({size} bytes)")
        results.append({"key": key, "status": status, "bytes": size, "sha256": sha})
    return results


def remove(client: S3Like, months: Sequence[str]) -> list[dict[str, Any]]:
    """Delete the trip files of ``months`` (absent ones are reported, not an error)."""
    results = []
    for month in months:
        key = month_key(month)
        if remote_state(client, key) is None:
            status = "absent"
        else:
            client.delete_object(Bucket=BUCKET, Key=key)
            status = "removed"
        log(f"{status:9} {key}")
        results.append({"month": month, "key": key, "status": status})
    return results


# --------------------------------------------------------------------------- plumbing
def log(message: str) -> None:
    """Progress line on stderr."""
    print(message, file=sys.stderr, flush=True)


def read_env(path: Path) -> dict[str, str]:
    """``KEY=VALUE`` lines of a dotenv file."""
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def make_client(endpoint: str, env: dict[str, str]) -> S3Like:
    """boto3 S3 client with the full-access key of ``deploy/.env``."""
    import boto3
    from botocore.config import Config

    missing = [k for k in ("S3_ACCESS_KEY_ID", "S3_SECRET_ACCESS_KEY") if not env.get(k)]
    if missing:
        raise PublishError(f"{ENV_FILE.name}: missing {', '.join(missing)}")
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=env["S3_ACCESS_KEY_ID"],
        aws_secret_access_key=env["S3_SECRET_ACCESS_KEY"],
        region_name=env.get("S3_REGION") or "us-east-1",
        config=Config(s3={"addressing_style": "path"}, retries={"max_attempts": 3}),
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Command-line flags."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--mirror", type=Path, help="local mirror folder (TLC layout)")
    p.add_argument("--months", help="2023-09..2023-12 or a comma-separated list of months")
    p.add_argument("--misc", action="store_true", help="also the zone lookup CSV and shapefile ZIP")
    p.add_argument(
        "--remove", action="append", default=[], metavar="MONTH", help="delete a month's file"
    )
    p.add_argument("--endpoint", default=ENDPOINT, help=f"S3 endpoint (default {ENDPOINT})")
    p.add_argument("--env-file", type=Path, default=ENV_FILE, help="credentials (deploy/.env)")
    args = p.parse_args(argv)
    if not (args.months or args.misc or args.remove):
        p.error("nothing to do: give --months, --misc and/or --remove")
    return args


def run(args: argparse.Namespace, client: S3Like | None = None) -> dict[str, Any]:
    """Validate everything first, then upload and remove; the JSON result."""
    months = parse_months(args.months) if args.months else []
    removals = parse_months(",".join(args.remove)) if args.remove else []
    if set(months) & set(removals):
        raise PublishError(
            f"a month is both published and removed: {sorted(set(months) & set(removals))}"
        )
    pairs = plan(args.mirror, months, args.misc)
    if client is None:
        client = make_client(args.endpoint, read_env(args.env_file))
    started = datetime.now(UTC)
    published = publish(client, pairs)
    removed = remove(client, removals)
    return {
        "bucket": BUCKET,
        "endpoint": args.endpoint,
        "mirror": str(args.mirror) if args.mirror else None,
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(UTC).isoformat(),
        "published": published,
        "removed": removed,
        "uploaded_bytes": sum(r["bytes"] for r in published if r["status"] != "unchanged"),
    }


def main(argv: Sequence[str] | None = None, client: S3Like | None = None) -> int:
    """Exit 0 on success, 2 on bad arguments or a missing file (nothing uploaded then)."""
    args = parse_args(argv)
    try:
        result = run(args, client)
    except PublishError as exc:
        log(f"error: {exc}")
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
