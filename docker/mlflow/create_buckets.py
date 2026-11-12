"""One-shot job: create the platform buckets on the S3 gateway (idempotent).

Environment: ``S3_ENDPOINT_URL``, ``AWS_ACCESS_KEY_ID``, ``AWS_SECRET_ACCESS_KEY``,
``AWS_DEFAULT_REGION`` and ``MLOPS_BUCKETS`` (comma-separated bucket names).
Exits non-zero if the gateway is not reachable within ``S3_WAIT_SECONDS`` (default 120).
"""

from __future__ import annotations

import os
import sys
import time

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError


def main() -> int:
    """Create every missing bucket and print the final bucket list."""
    endpoint = os.environ["S3_ENDPOINT_URL"]
    buckets = [b.strip() for b in os.environ["MLOPS_BUCKETS"].split(",") if b.strip()]
    deadline = time.monotonic() + float(os.environ.get("S3_WAIT_SECONDS", "120"))
    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint,
        config=Config(retries={"max_attempts": 2}, s3={"addressing_style": "path"}),
    )
    while True:
        try:
            existing = {b["Name"] for b in s3.list_buckets().get("Buckets", [])}
            break
        except (BotoCoreError, ClientError) as exc:
            if time.monotonic() > deadline:
                print(f"create-buckets: S3 gateway {endpoint} not ready: {exc}", file=sys.stderr)
                return 1
            time.sleep(2)
    for name in buckets:
        if name in existing:
            print(f"create-buckets: {name} exists")
            continue
        s3.create_bucket(Bucket=name)
        print(f"create-buckets: {name} created")
    final = sorted(b["Name"] for b in s3.list_buckets().get("Buckets", []))
    missing = sorted(set(buckets) - set(final))
    print(f"create-buckets: buckets now {final}")
    if missing:
        print(f"create-buckets: still missing {missing}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
