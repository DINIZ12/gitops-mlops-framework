"""Load test of the model API in the kind cluster "mlops" (experiment E9: PR1, PR2, FR12 levels).

The load generator is vegeta (github.com/tsenart/vegeta): the official release binary for
linux amd64 of the version pinned below. The script downloads the release archive once into a
cache folder outside Git (``%LOCALAPPDATA%/mlops-load-test``, as ``scripts/ci_local.py`` keeps
its Trivy cache), checks the archive's sha256 against the value written here (from the release's
checksum file) and refuses a mismatch. The binary runs, mounted read-only, in a container of an
image the repository already pins by tag and digest (``RUNNER_IMAGE``) on the Docker network
``kind``, and reaches the model API through the node container's NodePort
(``http://mlops-control-plane:<service.nodePort of deploy/kind/model-api-values.yaml>``).

Protocol of a run of record (definitions and rules: docs/load-test.md):

1. Preconditions, checked and recorded; the run is refused (no request sent) when one fails:
   Rollout ``model-api`` Healthy, its ready replicas equal to the autoscaler's minimum, no pod
   of a promotion run active in ``mlops-core``, the Service's NodePort equal to the values
   file's, the node container on the network ``kind``. The deployed model version and image
   digest are recorded.
2. Rate levels 10, 25, 50, 100, 200, 300 requests/s (``--rates``), 180 s each
   (``--step-seconds``), one after the other without a pause, at a constant rate. One trip per
   request, ``POST /v1/predict``: 1,000 distinct trips of the validated batch 2023-12 (seeded
   choice, seed 42, from the record-rule population; bodies built by ``trip_request`` of
   ``scripts/e2e_compose.py`` and checked with the API's own request model), cycled. Header
   ``X-Traffic-Class: warmup``, as the release warm-up and the replay's background load send
   it, so the monitoring of live traffic ignores these requests. Keep-alive on, 10 s time-out.
   A sample every 5 s: ready replicas, the autoscaler's current and desired replicas and CPU
   reading, pod restarts.
3. After the last level, the seconds until the replicas are back at the autoscaler's minimum
   (limit ``--return-limit``, default 900 s; reaching it is recorded, not an error).
4. Per level, from vegeta's raw results (and vegeta's own JSON report next to it): requests,
   offered rate, 2xx answers, error share, 2xx answers per second, latency mean / median /
   95th / 99th percentile / maximum, for the whole level and its last 60 s; status codes; the
   first error texts; replicas; scale-up times. Verdicts ``pr1_met`` and ``pr2_met`` by the
   rules in :data:`RULES` (fixed before any run).

``--trial``: one level of 10 requests/s for 20 s, no verdicts, result marked ``"trial": true``.

Output: a new folder ``reports/load-test-<UTC stamp>/`` (``reports/load-test-trial-<stamp>/``
with ``--trial``; ``--out`` sets another, an existing folder is refused) with ``result.json``
(also printed on stdout), ``samples.csv``, per level vegeta's JSON report
(``level-<rate>-report.json``) and histogram report (``level-<rate>-hist.txt``), and
``console.txt`` (the log lines of stderr). vegeta's raw results, their CSV encoding and the
targets file stay in ``raw/`` of that folder, which Git ignores.

Usage (repository root; ``--data-root`` when ``data/`` is not in this checkout)::

    uv run python scripts/load_test.py --trial
    uv run python scripts/load_test.py
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import importlib.util
import io
import json
import os
import shutil
import statistics
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any


def _load_script(name: str) -> ModuleType:
    """Another script of this folder as a module (the way the tests load scripts)."""
    path = Path(__file__).resolve().parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_load_test_{name}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


smoke = _load_script("cluster_smoke")  # kubectl helpers, Rollout and autoscaler readings
e2e = _load_script("e2e_compose")  # trip_request (request body of one trip), percentile

REPO_ROOT = Path(__file__).resolve().parents[1]
VALUES_FILE = REPO_ROOT / "deploy" / "kind" / "model-api-values.yaml"

# vegeta: official release, linux amd64; sha256 from vegeta_12.13.0_checksums.txt of the
# release v12.13.0 (equal to the asset digest GitHub lists for the release).
VEGETA_VERSION = "12.13.0"
VEGETA_ASSET = f"vegeta_{VEGETA_VERSION}_linux_amd64.tar.gz"
VEGETA_URL = f"https://github.com/tsenart/vegeta/releases/download/v{VEGETA_VERSION}/{VEGETA_ASSET}"
VEGETA_SHA256 = "e8759ce45c14e18374bdccd3ba6068197bc3a9f9b7e484db3837f701b9d12e61"
VEGETA_MEMBER = "vegeta"  # the only file of the archive

# The image is pinned (tag and digest) in deploy/kind/airflow-values.yaml (xcom sidecar);
# tests/deploy/test_load_test.py keeps the two in step. Busybox gives `sleep` for the runner.
RUNNER_IMAGE = (
    "alpine:3.24.1@sha256:28bd5fe8b56d1bd048e5babf5b10710ebe0bae67db86916198a6eec434943f8b"
)
DOCKER_NETWORK = "kind"
NODE_CONTAINER = smoke.NODE_CONTAINER  # "mlops-control-plane"
VEGETA_DIR_IN_CONTAINER = "/opt/vegeta"
VEGETA_IN_CONTAINER = f"{VEGETA_DIR_IN_CONTAINER}/vegeta"
WORK_IN_CONTAINER = "/work"
RUNNER_SLEEP_S = 86400

PREDICT_PATH = "/v1/predict"
TRAFFIC_CLASS_HEADER = "X-Traffic-Class"  # services/model-api/src/model_api/app.py
TRAFFIC_CLASS = "warmup"  # not live: the monitoring of live traffic ignores it
REQUEST_TIMEOUT_S = 10
TRIP_MONTH = "2023-12"
TRIP_COUNT = 1000
TRIP_SEED = 42

DEFAULT_RATES = (10, 25, 50, 100, 200, 300)
DEFAULT_STEP_S = 180
TRIAL_RATE = 10
TRIAL_STEP_S = 20
SAMPLE_INTERVAL_S = 5.0
DEFAULT_RETURN_LIMIT_S = 900.0
LAST_WINDOW_S = 60
HIST_BUCKETS = "[0,10ms,25ms,50ms,75ms,100ms,150ms,200ms,300ms,500ms,1s,2s,5s,10s]"
MAX_ERROR_TEXTS = 5
CONSOLE_FILE = "console.txt"  # not *.log: .gitignore ignores *.log, the console is evidence

# The report's limits of PR1 and PR2 (and the 99 % rule of the test design); not options, not
# read from any other file.
PR1_RATE = 50
PR1_P95_LIMIT_S = 0.100
PR2_RATE = 200
PR2_ERROR_PERCENT_BELOW = 1
PR2_MAX_READY_REPLICAS = 4
OFFERED_MIN_PERCENT = 99

RULES: dict[str, Any] = {
    "pr1_met": (
        f"At the level of {PR1_RATE} requests/s, the 95th percentile of the latency over the "
        f"whole level is at most {PR1_P95_LIMIT_S:.3f} s. The value of the last "
        f"{LAST_WINDOW_S} s is reported next to it and does not change the verdict."
    ),
    "pr2_met": (
        f"At the level of {PR2_RATE} requests/s, the error share over the whole level is below "
        f"{PR2_ERROR_PERCENT_BELOW} %, the rate actually offered is at least "
        f"{OFFERED_MIN_PERCENT} % of {PR2_RATE}/s, and the maximum of ready replicas is at "
        f"most {PR2_MAX_READY_REPLICAS}. The level of 300 requests/s is reported and does not "
        "change the verdict."
    ),
    "client_limited": (
        f"A level whose offered rate is below {OFFERED_MIN_PERCENT} % of its target is marked "
        "client_limited: true (the client, not the API, was the limit)."
    ),
    "definitions": {
        "latency": "per request, from vegeta's raw results: sent to response read or error "
        "(time-outs and connection errors included); percentiles linear-interpolated",
        "error": "every request without a 2xx answer, time-outs and connection errors included",
        "offered_rate_per_s": "requests / (last send time - first send time), vegeta's 'rate'",
        "successes_per_s": "2xx answers / (end of the last answer - first send time)",
        "last_60_s": "requests sent at least step_seconds - 60 s after the level's first one",
        "ready_replicas": "status.readyReplicas of the Rollout, sampled every 5 s",
        "replicas_at_start": "the last sample taken at or before the level's start",
        "scale_up": "seconds from the level's start to the first sample in the level with more "
        "desired replicas than at its start, and to the first sample from then on in which "
        "the ready replicas reach the desired ones (that sample may lie after the level)",
        "return_to_minimum": "seconds from the end of the last level to the first sample with "
        "the autoscaler's current replicas and the ready replicas equal to its minimum",
    },
    "limits": {
        "pr1_rate_per_s": PR1_RATE,
        "pr1_p95_max_s": PR1_P95_LIMIT_S,
        "pr2_rate_per_s": PR2_RATE,
        "pr2_error_share_below": PR2_ERROR_PERCENT_BELOW / 100,
        "pr2_offered_min_share": OFFERED_MIN_PERCENT / 100,
        "pr2_max_ready_replicas": PR2_MAX_READY_REPLICAS,
    },
}

STATED_LIMITS = (
    "the load generator runs on the same workstation as the cluster (Docker Desktop)",
    "one node (kind cluster mlops)",
    "one run per level",
    "requests of one trip each",
)

#: ``open-pull-request-*`` ... are the pods of the promotion DAG's tasks (KubernetesPodOperator).
PROMOTION_POD_PREFIXES = ("open-pull-request-", "wait-merge-", "wait-rollout-", "revert-")
ACTIVE_POD_PHASES = ("Pending", "Running", "Unknown")
API_NAME_LABEL = ("app.kubernetes.io/name", "model-api")
SAMPLE_FIELDS = (
    "t_s",
    "utc",
    "phase",
    "ready_replicas",
    "rollout_replicas",
    "hpa_current_replicas",
    "hpa_desired_replicas",
    "cpu_utilization_pct",
    "api_pods",
    "pod_restarts",
    "error",
)


class LoadTestError(RuntimeError):
    """The load test cannot go on."""


class ChecksumError(LoadTestError):
    """A downloaded or cached file has another sha256 than the one written in the script."""


class PreconditionError(LoadTestError):
    """A precondition of the run failed; no request was sent."""


# --------------------------------------------------------------------------- outside contact
@dataclass
class Ops:
    """Everything that reaches outside the process (replaced by fakes in the tests)."""

    kubectl: Callable[[Sequence[str]], str]
    docker: Callable[[Sequence[str], float], tuple[int, str, str]]
    download: Callable[[str, Path], None]
    monotonic: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    now: Callable[[], datetime] = field(default=lambda: datetime.now(UTC))


def real_kubectl(args: Sequence[str]) -> str:
    """kubectl pinned to the kind context (``scripts/cluster_smoke.py``); stdout."""
    return smoke.kubectl(*args).stdout


def real_docker(args: Sequence[str], timeout: float) -> tuple[int, str, str]:
    """``docker <args>``: (exit code, stdout, stderr)."""
    proc = subprocess.run(
        [shutil.which("docker") or "docker", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


def real_download(url: str, dest: Path) -> None:
    """HTTPS download of ``url`` into ``dest``."""
    request = urllib.request.Request(url, headers={"User-Agent": "mlops-load-test"})
    with urllib.request.urlopen(request, timeout=300) as resp, dest.open("wb") as fh:
        shutil.copyfileobj(resp, fh)


def real_ops() -> Ops:
    return Ops(kubectl=real_kubectl, docker=real_docker, download=real_download)


class Console:
    """Log lines on stderr and in ``console.txt`` of the result folder."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self._lock = threading.Lock()

    def __call__(self, message: str) -> None:
        line = f"[{datetime.now(UTC).strftime('%H:%M:%S')}] {message}"
        with self._lock:
            print(line, file=sys.stderr, flush=True)
            if self.path is not None:
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")


# --------------------------------------------------------------------------- tool
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def default_tool_cache() -> Path:
    """User cache outside the repository (``%LOCALAPPDATA%``, else ``~/.cache``)."""
    base = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache"))
    return base / "mlops-load-test"


def ensure_vegeta(
    cache: Path, download: Callable[[str, Path], None], expected: str | None = None
) -> dict[str, Any]:
    """The verified vegeta binary in ``cache/vegeta-<version>/bin/vegeta``.

    The archive is downloaded once (to a temporary name, kept only when its sha256 is
    ``expected``, default :data:`VEGETA_SHA256`); on every run its sha256 is checked again and
    the binary is extracted afresh from it. A mismatch raises :class:`ChecksumError` and
    nothing is used.
    """
    expected = expected or VEGETA_SHA256
    folder = cache / f"vegeta-{VEGETA_VERSION}"
    archive = folder / VEGETA_ASSET
    folder.mkdir(parents=True, exist_ok=True)
    downloaded = False
    if not archive.is_file():
        partial = folder / f"{VEGETA_ASSET}.partial"
        download(VEGETA_URL, partial)
        actual = sha256_file(partial)
        if actual != expected:
            partial.unlink()
            raise ChecksumError(
                f"downloaded {VEGETA_ASSET} has sha256 {actual}, expected {expected}; refused"
            )
        partial.replace(archive)
        downloaded = True
    actual = sha256_file(archive)
    if actual != expected:
        raise ChecksumError(
            f"cached {archive} has sha256 {actual}, expected {expected}; refused "
            "(delete the file to download it again)"
        )
    bin_dir = folder / "bin"
    bin_dir.mkdir(exist_ok=True)
    binary = bin_dir / VEGETA_MEMBER
    with tarfile.open(archive, "r:gz") as tar:
        member = tar.getmember(VEGETA_MEMBER)
        if not member.isfile():
            raise LoadTestError(f"{VEGETA_MEMBER} in {VEGETA_ASSET} is not a regular file")
        source = tar.extractfile(member)
        if source is None:
            raise LoadTestError(f"cannot read {VEGETA_MEMBER} from {VEGETA_ASSET}")
        with source, binary.open("wb") as fh:
            shutil.copyfileobj(source, fh)
    return {
        "version": VEGETA_VERSION,
        "asset": VEGETA_ASSET,
        "url": VEGETA_URL,
        "archive_sha256": actual,
        "archive_sha256_expected": expected,
        "binary_sha256": sha256_file(binary),
        "downloaded_now": downloaded,
        "bin_dir": str(bin_dir),
    }


# --------------------------------------------------------------------------- requests
def read_node_port(path: Path = VALUES_FILE) -> int:
    """``service.nodePort`` of the model API's values file."""
    import yaml

    values = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    port = (values.get("service") or {}).get("nodePort")
    if isinstance(port, bool) or not isinstance(port, int):
        raise LoadTestError(f"{path} has no integer service.nodePort (got {port!r})")
    return port


def target_url(node_port: int) -> str:
    return f"http://{NODE_CONTAINER}:{node_port}{PREDICT_PATH}"


def select_trips(
    validated: Any, month: str = TRIP_MONTH, n: int = TRIP_COUNT, seed: int = TRIP_SEED
) -> list[dict[str, Any]]:
    """``n`` distinct trips of a validated batch as request fields, seeded choice.

    The population is the evaluation population (record rules of the data contract), the
    choice ``default_rng(seed).choice(..., replace=False)`` in record order, the fields those
    of ``trip_request`` (``scripts/e2e_compose.py``). Every trip must pass the API's request
    model (``model_api.schemas``, limits of ``configs/serving.yaml``) and the bodies must be
    distinct; otherwise :class:`LoadTestError`.
    """
    import numpy as np
    from pydantic import ValidationError

    from mlops_framework.common.config import load_data_contract, load_serving_config
    from mlops_framework.common.rules import apply_record_rules
    from mlops_framework.common.schema import enforce_schema
    from model_api.schemas import build_request_models

    contract = load_data_contract()
    canonical = enforce_schema(validated).frame
    kept = apply_record_rules(
        canonical, month, contract.record_rules, tuple(contract.columns.duplicate_key)
    ).reset_index(drop=True)
    if len(kept) < n:
        raise LoadTestError(f"only {len(kept)} trips in the population of {month}, need {n}")
    idx = np.sort(np.random.default_rng(seed).choice(len(kept), size=n, replace=False))
    rows = kept.iloc[idx].rename(columns={"lpep_pickup_datetime": "pickup_datetime"})
    trips = [e2e.trip_request(rec) for rec in rows.to_dict(orient="records")]
    _, request_model = build_request_models(load_serving_config().request)
    refused = 0
    for trip in trips:
        try:
            request_model.model_validate({"trips": [trip]})
        except ValidationError:
            refused += 1
    if refused:
        raise LoadTestError(f"{refused} of {n} chosen trips are refused by the request model")
    if len({json.dumps(t, sort_keys=True) for t in trips}) != n:
        raise LoadTestError("the chosen trips are not distinct")
    return trips


def load_trips(data_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The trips of the validated batch ``TRIP_MONTH`` under ``data_root`` and their source."""
    from mlops_framework.common.storage import DataStore, raw_key

    key = raw_key(TRIP_MONTH)
    path = Path(data_root) / "validated" / key
    if not path.is_file():
        raise LoadTestError(f"validated batch not found: {path} (see --data-root)")
    trips = select_trips(DataStore.local(data_root).read_parquet("validated", key))
    source = {
        "month": TRIP_MONTH,
        "stage": "validated",
        "key": key,
        "file_sha256": sha256_file(path),
        "population": "record rules of configs/data_contract.yaml (evaluation population)",
        "choice": f"numpy default_rng({TRIP_SEED}).choice(n, {TRIP_COUNT}, replace=False)",
        "trips": len(trips),
        "trips_sha256": hashlib.sha256(
            json.dumps(trips, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "body_builder": "trip_request of scripts/e2e_compose.py",
        "checked_with": "PredictRequest of model_api.schemas (configs/serving.yaml limits)",
    }
    return trips, source


def target_lines(trips: Sequence[Mapping[str, Any]], url: str) -> list[str]:
    """vegeta targets (``-format=json``): one POST of one trip per line, body base64."""
    header = {"Content-Type": ["application/json"], TRAFFIC_CLASS_HEADER: [TRAFFIC_CLASS]}
    lines = []
    for trip in trips:
        body = json.dumps({"trips": [trip]}, separators=(",", ":")).encode("utf-8")
        target = {
            "method": "POST",
            "url": url,
            "body": base64.b64encode(body).decode("ascii"),
            "header": header,
        }
        lines.append(json.dumps(target, separators=(",", ":")))
    return lines


# --------------------------------------------------------------------------- command lines
def level_stem(rate: int) -> str:
    return f"level-{rate:03d}"


def runner_command(name: str, bin_dir: Path, work_dir: Path) -> list[str]:
    """``docker run`` of the long-lived load container on the network ``kind``."""
    return [
        "run",
        "-d",
        "--rm",
        "--name",
        name,
        "--network",
        DOCKER_NETWORK,
        "--mount",
        f"type=bind,source={bin_dir},target={VEGETA_DIR_IN_CONTAINER},readonly",
        "--mount",
        f"type=bind,source={work_dir},target={WORK_IN_CONTAINER}",
        RUNNER_IMAGE,
        "sleep",
        str(RUNNER_SLEEP_S),
    ]


def attack_command(container: str, rate: int, seconds: int) -> list[str]:
    """``docker exec`` of one constant-rate vegeta attack (raw results into ``raw/``)."""
    stem = level_stem(rate)
    return [
        "exec",
        container,
        VEGETA_IN_CONTAINER,
        "attack",
        "-format=json",
        f"-targets={WORK_IN_CONTAINER}/raw/targets.jsonl",
        f"-rate={rate}/1s",
        f"-duration={seconds}s",
        f"-timeout={REQUEST_TIMEOUT_S}s",
        "-keepalive=true",
        f"-name=rate-{rate}",
        f"-output={WORK_IN_CONTAINER}/raw/{stem}.bin",
    ]


def report_commands(container: str, rate: int) -> list[list[str]]:
    """vegeta's JSON report, histogram report and CSV encoding of one level's raw results."""
    stem = level_stem(rate)
    raw = f"{WORK_IN_CONTAINER}/raw/{stem}.bin"
    head = ["exec", container, VEGETA_IN_CONTAINER]
    return [
        [*head, "report", "-type=json", f"-output={WORK_IN_CONTAINER}/{stem}-report.json", raw],
        [
            *head,
            "report",
            f"-type=hist{HIST_BUCKETS}",
            f"-output={WORK_IN_CONTAINER}/{stem}-hist.txt",
            raw,
        ],
        [*head, "encode", "-to=csv", f"-output={WORK_IN_CONTAINER}/raw/{stem}.csv", raw],
    ]


# --------------------------------------------------------------------------- results
@dataclass(frozen=True)
class Hit:
    """One request of vegeta's raw results."""

    ts_ns: int  # sent at (Unix ns, clock of the load container)
    code: int  # HTTP status; 0 when no HTTP answer came (time-out, connection error)
    latency_ns: int
    error: str = ""


def parse_results_csv(text: str) -> list[Hit]:
    """vegeta's CSV encoding: time stamp ns, code, latency ns, bytes out, bytes in, error, ..."""
    return [
        Hit(int(row[0]), int(row[1]), int(row[2]), row[5])
        for row in csv.reader(io.StringIO(text))
        if row
    ]


def is_success(code: int) -> bool:
    return 200 <= code < 300


def latency_summary(seconds: Sequence[float]) -> dict[str, float | None]:
    """Mean, median, 95th and 99th percentile and maximum in seconds (1 ns resolution)."""
    if not seconds:
        return dict.fromkeys(("mean", "p50", "p95", "p99", "max"))
    return {
        "mean": round(statistics.fmean(seconds), 9),
        "p50": round(e2e.percentile(seconds, 50), 9),
        "p95": round(e2e.percentile(seconds, 95), 9),
        "p99": round(e2e.percentile(seconds, 99), 9),
        "max": round(max(seconds), 9),
    }


def window_stats(hits: Sequence[Hit]) -> dict[str, Any]:
    """Counts, rates, latency and errors of a set of requests."""
    n = len(hits)
    if n == 0:
        return {
            "requests": 0,
            "offered_rate_per_s": None,
            "successes_2xx": 0,
            "errors": 0,
            "error_share": None,
            "successes_per_s": None,
            "latency_s": latency_summary([]),
            "status_codes": {},
            "first_errors": [],
        }
    first = min(h.ts_ns for h in hits)
    last = max(h.ts_ns for h in hits)
    end = max(h.ts_ns + h.latency_ns for h in hits)
    ok = sum(1 for h in hits if is_success(h.code))
    errors: list[str] = []
    for h in sorted(hits, key=lambda h: h.ts_ns):
        if is_success(h.code):
            continue
        text = h.error or f"HTTP {h.code}"
        if text not in errors:
            errors.append(text)
            if len(errors) == MAX_ERROR_TEXTS:
                break
    codes = Counter(h.code for h in hits)
    return {
        "requests": n,
        "offered_rate_per_s": round(n / ((last - first) / 1e9), 6) if last > first else None,
        "successes_2xx": ok,
        "errors": n - ok,
        "error_share": round((n - ok) / n, 9),
        "successes_per_s": round(ok / ((end - first) / 1e9), 6) if end > first else None,
        "latency_s": latency_summary([h.latency_ns / 1e9 for h in hits]),
        "status_codes": {str(code): codes[code] for code in sorted(codes)},
        "first_errors": errors,
    }


def client_limited(offered: float | None, target: int) -> bool:
    """The offered rate is below ``OFFERED_MIN_PERCENT`` % of the target (or unknown)."""
    return offered is None or offered < target * OFFERED_MIN_PERCENT / 100


def _ok(samples: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [s for s in samples if not s.get("error")]


def _start_sample(
    samples: Sequence[Mapping[str, Any]], start_s: float, end_s: float
) -> Mapping[str, Any] | None:
    before = [s for s in samples if s["t_s"] <= start_s]
    if before:
        return before[-1]
    inside = [s for s in samples if start_s <= s["t_s"] <= end_s]
    return inside[0] if inside else None


def level_replicas(
    samples: Sequence[Mapping[str, Any]], start_s: float, end_s: float
) -> dict[str, Any]:
    """Replicas, CPU and restarts at the start and end of a level and the maxima within it."""
    ok = _ok(samples)
    start = _start_sample(ok, start_s, end_s)
    inside = [s for s in ok if start_s <= s["t_s"] <= end_s]
    span = ([start] if start is not None else []) + [s for s in inside if s is not start]
    end = inside[-1] if inside else start

    def peak(key: str) -> Any:
        values = [s[key] for s in span if s.get(key) is not None]
        return max(values) if values else None

    def at(sample: Mapping[str, Any] | None, key: str) -> Any:
        return None if sample is None else sample.get(key)

    return {
        "ready_at_start": at(start, "ready_replicas"),
        "ready_at_end": at(end, "ready_replicas"),
        "ready_max": peak("ready_replicas"),
        "desired_at_start": at(start, "hpa_desired_replicas"),
        "desired_at_end": at(end, "hpa_desired_replicas"),
        "desired_max": peak("hpa_desired_replicas"),
        "cpu_utilization_pct_max": peak("cpu_utilization_pct"),
        "pod_restarts_at_start": at(start, "pod_restarts"),
        "pod_restarts_at_end": at(end, "pod_restarts"),
        "samples_in_level": len(inside),
    }


def scale_up(samples: Sequence[Mapping[str, Any]], start_s: float, end_s: float) -> dict[str, Any]:
    """Seconds from the level's start to the first increase of the desired replicas and to
    all desired pods ready (both null when the desired replicas did not rise in the level)."""
    ok = _ok(samples)
    start = _start_sample(ok, start_s, end_s)
    base = None if start is None else start.get("hpa_desired_replicas")
    rise = next(
        (
            s
            for s in ok
            if start_s < s["t_s"] <= end_s
            and base is not None
            and (s.get("hpa_desired_replicas") or 0) > base
        ),
        None,
    )
    if rise is None:
        return {
            "desired_before": base,
            "desired_after": None,
            "seconds_to_desired_increase": None,
            "seconds_to_all_desired_ready": None,
            "ready_after_level_end": None,
        }
    ready = next(
        (
            s
            for s in ok
            if s["t_s"] >= rise["t_s"]
            and s.get("hpa_desired_replicas") is not None
            and (s.get("ready_replicas") or 0) >= s["hpa_desired_replicas"]
        ),
        None,
    )
    return {
        "desired_before": base,
        "desired_after": rise["hpa_desired_replicas"],
        "seconds_to_desired_increase": round(rise["t_s"] - start_s, 3),
        "seconds_to_all_desired_ready": None if ready is None else round(ready["t_s"] - start_s, 3),
        "ready_after_level_end": None if ready is None else ready["t_s"] > end_s,
    }


def return_to_minimum(
    samples: Sequence[Mapping[str, Any]], end_s: float, minimum: int | None
) -> dict[str, Any] | None:
    """The first sample after ``end_s`` at the autoscaler's minimum (None: not yet)."""
    for s in _ok(samples):
        if (
            s["t_s"] >= end_s
            and minimum is not None
            and s.get("hpa_current_replicas") == minimum
            and s.get("ready_replicas") == minimum
        ):
            return {"seconds": round(s["t_s"] - end_s, 3), "at_utc": s["utc"]}
    return None


def level_summary(
    rate: int,
    seconds: int,
    hits: Sequence[Hit],
    samples: Sequence[Mapping[str, Any]],
    start_s: float,
    end_s: float,
) -> dict[str, Any]:
    """Everything the result records for one level (without the run bookkeeping)."""
    whole = window_stats(hits)
    if hits:
        cut = min(h.ts_ns for h in hits) + max(0, seconds - LAST_WINDOW_S) * 1_000_000_000
        last = window_stats([h for h in hits if h.ts_ns >= cut])
    else:
        last = window_stats([])
    return {
        "target_rate_per_s": rate,
        "seconds": seconds,
        "whole_level": whole,
        "last_60_s": last,
        "client_limited": client_limited(whole["offered_rate_per_s"], rate),
        "replicas": level_replicas(samples, start_s, end_s),
        "scale_up": scale_up(samples, start_s, end_s),
    }


def verdicts(levels: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """``pr1_met``, ``pr2_met`` and the numbers each rests on (None: level missing)."""
    by_rate = {lv["target_rate_per_s"]: lv for lv in levels if "whole_level" in lv}
    out: dict[str, Any] = {}
    pr1 = by_rate.get(PR1_RATE)
    p95 = None if pr1 is None else pr1["whole_level"]["latency_s"]["p95"]
    if pr1 is None or p95 is None:
        out["pr1_met"] = None
        out["pr1_basis"] = {"reason": f"no measured level of {PR1_RATE} requests/s"}
    else:
        out["pr1_met"] = p95 <= PR1_P95_LIMIT_S
        out["pr1_basis"] = {
            "p95_whole_level_s": p95,
            "p95_last_60_s_s": pr1["last_60_s"]["latency_s"]["p95"],
            "limit_s": PR1_P95_LIMIT_S,
            "client_limited": pr1["client_limited"],
        }
    pr2 = by_rate.get(PR2_RATE)
    whole = None if pr2 is None else pr2["whole_level"]
    ready_max = None if pr2 is None else pr2["replicas"]["ready_max"]
    if pr2 is None or not whole["requests"] or ready_max is None:
        out["pr2_met"] = None
        out["pr2_basis"] = {
            "reason": f"no measured level of {PR2_RATE} requests/s with replica samples"
        }
    else:
        offered = whole["offered_rate_per_s"]
        conditions = {
            "error_share_below_limit": whole["errors"] * 100
            < whole["requests"] * PR2_ERROR_PERCENT_BELOW,
            "offered_rate_at_least_limit": offered is not None
            and offered >= PR2_RATE * OFFERED_MIN_PERCENT / 100,
            "ready_replicas_max_within_limit": ready_max <= PR2_MAX_READY_REPLICAS,
        }
        out["pr2_met"] = all(conditions.values())
        out["pr2_basis"] = {
            "error_share": whole["error_share"],
            "offered_rate_per_s": offered,
            "ready_replicas_max": ready_max,
            "conditions": conditions,
        }
    return out


# --------------------------------------------------------------------------- cluster readings
def _items(listing: Mapping[str, Any], kind: str) -> list[dict[str, Any]]:
    return [i for i in listing.get("items", []) if i.get("kind") == kind]


def _named(listing: Mapping[str, Any], kind: str, name: str) -> dict[str, Any] | None:
    return next((i for i in _items(listing, kind) if i["metadata"]["name"] == name), None)


def api_pods(listing: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Pods of the model API (not the warm-up Job pods), not being deleted."""
    key, value = API_NAME_LABEL
    return [
        p
        for p in _items(listing, "Pod")
        if (p["metadata"].get("labels") or {}).get(key) == value
        and not p["metadata"].get("deletionTimestamp")
    ]


def sample_from_listing(listing: Mapping[str, Any]) -> dict[str, Any]:
    """Replicas, autoscaler reading and restarts from ``kubectl get rollout,hpa,pods``."""
    ro = _named(listing, "Rollout", smoke.RELEASE)
    hpa = _named(listing, "HorizontalPodAutoscaler", smoke.RELEASE)
    if ro is None or hpa is None:
        raise LoadTestError("Rollout or HorizontalPodAutoscaler model-api not found")
    reading = smoke.autoscale_sample(hpa, ro)
    pods = api_pods(listing)
    return {
        "ready_replicas": reading["ready_pods"] or 0,
        "rollout_replicas": reading["rollout_replicas"],
        "hpa_current_replicas": reading["hpa_current_replicas"],
        "hpa_desired_replicas": reading["hpa_desired_replicas"],
        "cpu_utilization_pct": reading["cpu_utilization_pct"],
        "api_pods": len(pods),
        "pod_restarts": sum(
            int(cs.get("restartCount", 0))
            for p in pods
            for cs in (p.get("status") or {}).get("containerStatuses") or []
        ),
    }


SAMPLE_ARGS = ("-n", smoke.SERVING_NS, "get", "rollout,hpa,pods", "-o", "json")
PRECONDITION_ARGS = ("-n", smoke.SERVING_NS, "get", "rollout,hpa,pods,service", "-o", "json")
CORE_PODS_ARGS = ("-n", smoke.CORE_NS, "get", "pods", "-o", "json")


def active_promotion_pods(core: Mapping[str, Any]) -> list[str]:
    """Names of pods of a promotion run in ``mlops-core`` that have not finished."""
    return sorted(
        p["metadata"]["name"]
        for p in _items(core, "Pod")
        if p["metadata"]["name"].startswith(PROMOTION_POD_PREFIXES)
        and (p.get("status") or {}).get("phase") in ACTIVE_POD_PHASES
    )


def network_containers(inspect_output: str) -> list[str]:
    """Container names attached to a network (``docker network inspect`` output)."""
    networks = json.loads(inspect_output)
    return sorted(c.get("Name", "") for n in networks for c in (n.get("Containers") or {}).values())


def preconditions(
    serving: Mapping[str, Any],
    core: Mapping[str, Any],
    *,
    values_node_port: int,
    network_members: Sequence[str],
) -> dict[str, Any]:
    """The checked and recorded preconditions; ``ok`` is False when any one fails."""
    problems: list[str] = []
    ro = _named(serving, "Rollout", smoke.RELEASE) or {}
    hpa = _named(serving, "HorizontalPodAutoscaler", smoke.RELEASE) or {}
    svc = _named(serving, "Service", smoke.RELEASE) or {}
    status = ro.get("status") or {}
    phase = status.get("phase")
    if phase != "Healthy":
        problems.append(f"Rollout {smoke.RELEASE} is {phase}, not Healthy")
    ready = status.get("readyReplicas") or 0
    minimum = (hpa.get("spec") or {}).get("minReplicas")
    if minimum is None or ready != minimum:
        problems.append(f"{ready} ready replicas, autoscaler minimum {minimum}")
    active = active_promotion_pods(core)
    if active:
        problems.append(f"promotion run active: {', '.join(active)}")
    service_ports = [p.get("nodePort") for p in (svc.get("spec") or {}).get("ports") or []]
    if values_node_port not in service_ports:
        problems.append(f"Service node ports {service_ports}, values file {values_node_port}")
    if NODE_CONTAINER not in network_members:
        problems.append(f"{NODE_CONTAINER} is not on the Docker network {DOCKER_NETWORK}")
    template = ((ro.get("spec") or {}).get("template") or {}).get("spec") or {}
    image = ((template.get("containers") or [{}])[0]).get("image")
    pods = api_pods(serving)
    hpa_spec = hpa.get("spec") or {}
    return {
        "ok": not problems,
        "problems": problems,
        "rollout": {
            "phase": phase,
            "settled": bool(ro) and smoke.rollout_settled(ro),
            "ready_replicas": ready,
            "stable_hash": status.get("stableRS"),
        },
        "autoscaler": {
            "min_replicas": minimum,
            "max_replicas": hpa_spec.get("maxReplicas"),
            "target": [
                (m.get("resource") or {}).get("target") for m in hpa_spec.get("metrics") or []
            ],
            **(smoke.autoscale_sample(hpa, ro) if hpa and ro else {}),
        },
        "promotion_pods_active": active,
        "deployed": {
            "model_version": smoke.container_env(ro, "MODEL_VERSION") if ro else None,
            "image": image,
            "image_digest": image.split("@", 1)[1] if image and "@" in image else None,
            "pods": sorted(p["metadata"]["name"] for p in pods),
            "pod_image_ids": sorted(
                {
                    cs.get("imageID")
                    for p in pods
                    for cs in (p.get("status") or {}).get("containerStatuses") or []
                }
            ),
        },
        "node_port": {"values_file": values_node_port, "service": service_ports},
        "docker_network": {
            "name": DOCKER_NETWORK,
            "node_container_attached": NODE_CONTAINER in network_members,
        },
    }


# --------------------------------------------------------------------------- sampler
class Sampler(threading.Thread):
    """A sample of replicas, autoscaler and restarts every ``SAMPLE_INTERVAL_S`` seconds."""

    def __init__(self, ops: Ops, t0: float, console: Callable[[str], None]) -> None:
        super().__init__(daemon=True, name="load-test-sampler")
        self.ops = ops
        self.t0 = t0
        self.console = console
        self.interval = SAMPLE_INTERVAL_S
        self.phase = "before"
        self._samples: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._stop_event = threading.Event()

    def sample(self) -> dict[str, Any]:
        t = self.ops.monotonic() - self.t0
        utc = self.ops.now().isoformat(timespec="milliseconds")
        try:
            reading: dict[str, Any] = sample_from_listing(json.loads(self.ops.kubectl(SAMPLE_ARGS)))
            reading["error"] = None
        except Exception as exc:  # recorded; sampling goes on
            reading = dict.fromkeys(SAMPLE_FIELDS[3:-1])
            reading["error"] = f"{type(exc).__name__}: {exc}"[:200]
        s = {"t_s": round(t, 3), "utc": utc, "phase": self.phase, **reading}
        with self._lock:
            self._samples.append(s)
        self.console(
            f"{s['t_s']:8.1f}s {s['phase']:>9} ready={s['ready_replicas']} "
            f"hpa={s['hpa_current_replicas']}->{s['hpa_desired_replicas']} "
            f"cpu={s['cpu_utilization_pct']} restarts={s['pod_restarts']}"
            + (f" error={s['error']}" if s["error"] else "")
        )
        return s

    def run(self) -> None:
        k = 1
        while True:
            wait = self.t0 + k * self.interval - self.ops.monotonic()
            if self._stop_event.wait(max(0.0, wait)):
                return
            self.sample()
            k = max(k + 1, int((self.ops.monotonic() - self.t0) / self.interval) + 1)

    def samples(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._samples)

    def stop(self) -> None:
        self._stop_event.set()
        self.join(60)


def write_samples(path: Path, samples: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SAMPLE_FIELDS, lineterminator="\n")
        writer.writeheader()
        for s in samples:
            writer.writerow({k: s.get(k) for k in SAMPLE_FIELDS})


# --------------------------------------------------------------------------- run
def utc_stamp(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")


def result_folder(out: Path | None, stamp: str, trial: bool) -> Path:
    """The new result folder; an existing one is refused."""
    folder = out or REPO_ROOT / "reports" / f"load-test{'-trial' if trial else ''}-{stamp}"
    if folder.exists():
        raise LoadTestError(f"{folder} exists; a result folder is never reused")
    return folder


def parse_rates(text: str) -> tuple[int, ...]:
    try:
        rates = tuple(int(part) for part in text.split(",") if part.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(f"rates must be whole numbers: {text!r}") from None
    if not rates or any(r <= 0 for r in rates):
        raise argparse.ArgumentTypeError(f"rates must be positive: {text!r}")
    if len(set(rates)) != len(rates):
        raise argparse.ArgumentTypeError(f"rates must not repeat: {text!r}")
    return rates


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--rates",
        type=parse_rates,
        help="comma list of requests/s (default: " + ",".join(map(str, DEFAULT_RATES)) + ")",
    )
    parser.add_argument(
        "--step-seconds", type=int, help=f"seconds per level (default {DEFAULT_STEP_S})"
    )
    parser.add_argument(
        "--return-limit",
        type=float,
        default=DEFAULT_RETURN_LIMIT_S,
        help="seconds to wait for the return to the minimum after the last level",
    )
    parser.add_argument(
        "--trial",
        action="store_true",
        help=f"one level of {TRIAL_RATE} requests/s for {TRIAL_STEP_S} s, no verdicts",
    )
    parser.add_argument("--out", type=Path, help="result folder (must not exist)")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT / "data",
        help="local data root holding validated/green/2023-12 (default: data/ of this checkout)",
    )
    parser.add_argument(
        "--tool-cache",
        type=Path,
        default=default_tool_cache(),
        help="cache folder for the vegeta release (outside the repository)",
    )
    return parser


def _plan(args: argparse.Namespace) -> tuple[tuple[int, ...], int]:
    if args.trial:
        if args.rates is not None or args.step_seconds is not None:
            raise LoadTestError("--trial has a fixed level; leave out --rates and --step-seconds")
        return (TRIAL_RATE,), TRIAL_STEP_S
    seconds = DEFAULT_STEP_S if args.step_seconds is None else args.step_seconds
    if seconds <= 0:
        raise LoadTestError("--step-seconds must be positive")
    return (args.rates or DEFAULT_RATES), seconds


def _docker_ok(ops: Ops, args: Sequence[str], timeout: float = 120) -> str:
    code, out, err = ops.docker(args, timeout)
    if code != 0:
        raise LoadTestError(f"docker {' '.join(args[:3])} exited {code}: {err.strip()[-800:]}")
    return out


def _rel(path: Path) -> str:
    return e2e.rel(path)


def run(args: argparse.Namespace, ops: Ops) -> tuple[int, dict[str, Any]]:
    """The whole load test; (exit code, result document)."""
    started = ops.now()
    rates, seconds = _plan(args)
    folder = result_folder(args.out, utc_stamp(started), args.trial)
    (folder / "raw").mkdir(parents=True)
    console = Console(folder / CONSOLE_FILE)
    result: dict[str, Any] = {
        "what": "load test of the model API, kind cluster mlops (experiment E9: PR1, PR2, FR12)",
        "trial": bool(args.trial),
        "status": "running",
        "error": None,
        "started_utc": started.isoformat(timespec="seconds"),
        "folder": _rel(folder),
        "settings": {
            "rates_per_s": list(rates),
            "step_seconds": seconds,
            "pause_between_levels_s": 0,
            "sample_interval_s": SAMPLE_INTERVAL_S,
            "return_limit_s": args.return_limit,
            "request_timeout_s": REQUEST_TIMEOUT_S,
            "keepalive": True,
            "trips_per_request": 1,
            "header": {TRAFFIC_CLASS_HEADER: TRAFFIC_CLASS},
        },
        "rules": RULES,
        "stated_limits": list(STATED_LIMITS),
    }
    from mlops_framework.common.lineage import git_info

    git = git_info(REPO_ROOT)
    result["git"] = {"commit": git.commit, "dirty": git.dirty}
    container = f"mlops-load-test-{utc_stamp(started).lower()}"
    sampler: Sampler | None = None
    runner_started = False
    levels: list[dict[str, Any]] = []
    code = 1
    try:
        console(f"result folder {folder}")
        tool = ensure_vegeta(args.tool_cache, ops.download)
        console(f"vegeta {tool['version']} archive sha256 {tool['archive_sha256']} verified")
        trips, source = load_trips(args.data_root)
        node_port = read_node_port()
        url = target_url(node_port)
        targets = folder / "raw" / "targets.jsonl"
        targets.write_text("\n".join(target_lines(trips, url)) + "\n", encoding="utf-8")
        result["requests"] = {
            **source,
            "target_url": url,
            "node_port_source": _rel(VALUES_FILE) + " (service.nodePort)",
            "targets_file": _rel(targets),
            "targets_sha256": sha256_file(targets),
        }
        result["tool"] = {
            "vegeta": {k: v for k, v in tool.items() if k != "bin_dir"},
            "image": RUNNER_IMAGE,
            "image_pinned_in": "deploy/kind/airflow-values.yaml",
            "network": DOCKER_NETWORK,
            "container": container,
        }
        members = network_containers(_docker_ok(ops, ["network", "inspect", DOCKER_NETWORK], 60))
        pre = preconditions(
            json.loads(ops.kubectl(PRECONDITION_ARGS)),
            json.loads(ops.kubectl(CORE_PODS_ARGS)),
            values_node_port=node_port,
            network_members=members,
        )
        result["preconditions"] = pre
        info = ops.docker(["info", "--format", "{{.NCPU}} {{.MemTotal}} {{.ServerVersion}}"], 60)
        if info[0] == 0 and len(info[1].split()) == 3:
            ncpu, mem, version = info[1].split()
            result["docker"] = {"cpus": int(ncpu), "memory_bytes": int(mem), "version": version}
        if not pre["ok"]:
            raise PreconditionError("preconditions not met: " + "; ".join(pre["problems"]))
        console(
            f"preconditions met: model version {pre['deployed']['model_version']}, "
            f"image {pre['deployed']['image']}, {pre['rollout']['ready_replicas']} ready"
        )
        runner_started = True  # from here on the container is removed at the end
        _docker_ok(ops, runner_command(container, Path(tool["bin_dir"]), folder), 300)
        version_text = _docker_ok(ops, ["exec", container, VEGETA_IN_CONTAINER, "-version"], 60)
        result["tool"]["vegeta"]["version_output"] = version_text.strip().splitlines()

        t0 = ops.monotonic()
        sampler = Sampler(ops, t0, console)
        sampler.sample()
        sampler.start()
        failure = None
        for rate in rates:
            sampler.phase = f"rate-{rate}"
            start_utc = ops.now()
            start_s = ops.monotonic() - t0
            console(f"level {rate}/s for {seconds} s")
            exit_code, _out, err = ops.docker(
                attack_command(container, rate, seconds), seconds + REQUEST_TIMEOUT_S + 120
            )
            end_s = ops.monotonic() - t0
            levels.append(
                {
                    "target_rate_per_s": rate,
                    "started_utc": start_utc.isoformat(timespec="milliseconds"),
                    "ended_utc": ops.now().isoformat(timespec="milliseconds"),
                    "start_s": round(start_s, 3),
                    "end_s": round(end_s, 3),
                    "attack_exit_code": exit_code,
                    "attack_stderr": err.strip()[-500:] or None,
                }
            )
            if exit_code != 0:
                failure = f"vegeta attack at {rate}/s exited {exit_code}"
                break
        sampler.phase = "return"
        last_end = levels[-1]["end_s"]
        console("levels done; vegeta reports, then the return to the minimum")
        for lv in levels:
            lv["report_errors"] = []
            for cmd in report_commands(container, lv["target_rate_per_s"]):
                rc, _out, err = ops.docker(cmd, 600)
                if rc != 0:
                    lv["report_errors"].append(f"{cmd[3]} exited {rc}: {err.strip()[-300:]}")
        minimum = pre["autoscaler"]["min_replicas"]
        while True:
            back = return_to_minimum(sampler.samples(), last_end, minimum)
            waited = ops.monotonic() - t0 - last_end
            if back is not None or waited >= args.return_limit:
                break
            ops.sleep(1.0)
        result["return_to_minimum"] = {
            "min_replicas": minimum,
            "reached": back is not None,
            "seconds_after_last_level": None if back is None else back["seconds"],
            "at_utc": None if back is None else back["at_utc"],
            "limit_s": args.return_limit,
            "limit_reached": back is None,
        }
        if failure is not None:
            raise LoadTestError(failure)
        result["status"] = "completed"
        code = 0
    except PreconditionError as exc:
        result["status"] = "refused"
        result["error"] = str(exc)
        console(f"refused: {exc}")
    except Exception as exc:  # recorded in the result; the exit code says it failed
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"[:1000]
        console(f"failed: {result['error']}")
    finally:
        if sampler is not None:
            sampler.stop()
        if runner_started:
            ops.docker(["rm", "-f", container], 120)
    samples = sampler.samples() if sampler is not None else []
    write_samples(folder / "samples.csv", samples)
    result["samples"] = {"file": "samples.csv", "count": len(samples)}
    result["levels"] = [_finish_level(folder, lv, seconds, samples) for lv in levels]
    if args.trial:
        result.update(pr1_met=None, pr2_met=None, verdicts="not evaluated (trial)")
    elif result["status"] == "completed":
        result.update(verdicts(result["levels"]))
    else:
        result.update(pr1_met=None, pr2_met=None, verdicts=f"not evaluated ({result['status']})")
    result["finished_utc"] = ops.now().isoformat(timespec="seconds")
    written = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    result["files"] = sorted(written | {"result.json"})
    (folder / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    console(f"wrote {folder / 'result.json'}")
    return code, result


def _finish_level(
    folder: Path, lv: Mapping[str, Any], seconds: int, samples: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """One level of the result: its bookkeeping, its numbers and vegeta's own report."""
    stem = level_stem(lv["target_rate_per_s"])
    report_path = folder / f"{stem}-report.json"
    csv_path = folder / "raw" / f"{stem}.csv"
    out = dict(lv)
    if not csv_path.is_file():
        out["error"] = f"no raw results ({_rel(csv_path)})"
        return out
    hits = parse_results_csv(csv_path.read_text(encoding="utf-8"))
    out.update(
        level_summary(lv["target_rate_per_s"], seconds, hits, samples, lv["start_s"], lv["end_s"])
    )
    out["vegeta_report"] = (
        json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else None
    )
    out["files"] = {
        "vegeta_report": report_path.name,
        "histogram": f"{stem}-hist.txt",
        "raw_results": f"raw/{stem}.bin",
        "raw_results_csv": f"raw/{stem}.csv",
    }
    return out


def main(argv: Sequence[str] | None = None, ops: Ops | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        code, result = run(args, ops or real_ops())
    except LoadTestError as exc:  # before the result folder exists (folder, options)
        print(json.dumps({"status": "refused", "error": str(exc)}, indent=2))
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())
