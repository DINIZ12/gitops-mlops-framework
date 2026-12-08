"""Warm-up requests of one canary analysis step (chart model-api, AnalysisTemplate *-warmup).

Runs in a Job with the model API image of the release; Python standard library only. Sends
WARMUP_REQUESTS requests, one at a time with WARMUP_INTERVAL_SECONDS between them, to
WARMUP_URL (the canary Service: only the pods of the new ReplicaSet) with the header
``X-Traffic-Class: warmup`` and a fixed, valid body. HTTP error answers are counted, not
judged: the Prometheus readings of the analysis judge them. The Job fails (exit 1) only when a
request got no HTTP answer at all after WARMUP_ATTEMPTS attempts (connection refused or reset,
timeout). Before the first request it waits (at most WARMUP_READY_TIMEOUT_SECONDS) until the
canary Service answers ``/ready`` with 200, so that endpoints of pods that are still starting or
already stopping do not count as unanswered requests. One JSON summary line goes to stdout.
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request

URL = os.environ["WARMUP_URL"]
REQUESTS = int(os.environ["WARMUP_REQUESTS"])
INTERVAL = float(os.environ["WARMUP_INTERVAL_SECONDS"])
TIMEOUT = float(os.environ["WARMUP_TIMEOUT_SECONDS"])
ATTEMPTS = int(os.environ["WARMUP_ATTEMPTS"])
CANARY_HASH = os.environ.get("CANARY_HASH", "")
READY_TIMEOUT = float(os.environ.get("WARMUP_READY_TIMEOUT_SECONDS", "120"))
READY_URL = URL.rsplit("/v1/", 1)[0] + "/ready"
BODY = json.dumps(
    {
        "trips": [
            {
                "pickup_datetime": "2023-12-14T08:30:00",
                "PULocationID": 74,
                "DOLocationID": 236,
                "trip_distance": 2.1,
                "VendorID": 2,
            }
        ]
    }
).encode("utf-8")


def send(index: int) -> tuple[int | None, str | None]:
    """One request; (HTTP status, None) or (None, last connection error)."""
    error = None
    for attempt in range(ATTEMPTS):
        request = urllib.request.Request(
            URL,
            data=BODY,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "X-Traffic-Class": "warmup",
                "X-Request-ID": f"warmup-{CANARY_HASH}-{index}"[:128],
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                response.read()
                return response.status, None
        except urllib.error.HTTPError as exc:  # an answer: counted, judged by Prometheus
            exc.read()
            return exc.code, None
        except (urllib.error.URLError, OSError) as exc:  # no answer: try again
            error = f"{type(exc).__name__}: {exc}"[:200]
            time.sleep(min(2.0, 0.5 * (attempt + 1)))
    return None, error


def wait_ready() -> tuple[float, int]:
    """Poll /ready of the canary Service until it answers 200 (or the time-out); (s, polls)."""
    started, polls = time.monotonic(), 0
    while time.monotonic() - started < READY_TIMEOUT:
        polls += 1
        try:
            with urllib.request.urlopen(READY_URL, timeout=TIMEOUT) as response:
                if response.status == 200:
                    break
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(1.0)
    return round(time.monotonic() - started, 2), polls


def main() -> int:
    ready_wait_s, ready_polls = wait_ready()
    started = time.monotonic()
    statuses: dict[str, int] = {}
    unanswered = 0
    last_error = None
    for index in range(REQUESTS):
        status, error = send(index)
        if status is None:
            unanswered += 1
            last_error = error
        else:
            statuses[str(status)] = statuses.get(str(status), 0) + 1
        if index < REQUESTS - 1:
            time.sleep(INTERVAL)
    summary = {
        "url": URL,
        "canary_hash": CANARY_HASH,
        "requests": REQUESTS,
        "answered": REQUESTS - unanswered,
        "unanswered": unanswered,
        "statuses": statuses,
        "seconds": round(time.monotonic() - started, 2),
        "ready_wait_seconds": ready_wait_s,
        "ready_polls": ready_polls,
        "last_error": last_error,
    }
    print(json.dumps(summary), flush=True)
    return 1 if unanswered else 0


if __name__ == "__main__":
    sys.exit(main())
