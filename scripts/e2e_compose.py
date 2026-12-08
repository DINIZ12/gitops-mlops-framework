"""End-to-end check of the M2 chain on the Docker Compose platform, with one command.

Usage (from the repository root, Git Bash or PowerShell)::

    uv run python scripts/e2e_compose.py --mirror <dir with trip-data/...>        # all steps
    uv run python scripts/e2e_compose.py --mirror <dir> --steps parity,latency    # some steps
    uv run python scripts/e2e_compose.py --resume reports/e2e/e2e-<ts>.json       # continue

Steps (in this order; ``--steps`` / ``--skip`` select, ``--resume`` skips passed ones):

``stack``           compose/.env from the template if missing; core up (MLflow with login),
                    healthy; the one-shot jobs check-config, create-buckets and
                    mlflow-init-users exit 0
``build-trainer``   build ``mlops-training`` at HEAD (``GIT_COMMIT`` = full hash); time, size
``pipeline``        ingestion (mirror mounted read-only), validation, features on S3, in the
                    trainer container, for 2023-09 .. 2024-01
``s3-parity``       raw objects in S3 have the sha256 of ``data/raw``; S3 feature tables (and
                    validated batches) equal the local ones (rows, columns, dtypes, values)
``train-initial``   train batch 2023-12 in the container (seed 42, full config) while the
                    footprint of the whole project is sampled; gate pass without champion,
                    new version as @challenger; comparison with the Windows host reference
``bootstrap``       ``mlops registry bootstrap-champion --version <initial version>`` (repeated
                    with ``--force`` when the initial version is already champion, so that its
                    reference data are published); the reference data are in bucket
                    ``reference``
``train-second``    train batch 2024-01 in the container against the champion; gate report
``build-api``       build ``mlops-model-api`` at HEAD; time, size
``serve``           start profile ``serving`` with the initial version; time to /ready, load
                    time, memory
``parity``          N seeded trips of the 2024-01 evaluation population through
                    ``POST /v1/predict`` vs the registered model offline on the stored rows
``latency``         smoke: warm-up, then sequential single-trip requests; p50/p95/p99 and the
                    server-side histogram mean (not the PR1 load test)
``reproducibility`` ``scripts/check_reproducibility.py`` from the host (local ``data/``)
``drills``          (a) MLflow down while serving, (b) API restart while MLflow is down,
                    (c) API started with a version that does not exist
``restore``         core and the model API (initial version) running and healthy

Each step writes its checks and measurements into one JSON report
``reports/e2e/e2e-<UTC timestamp>.json`` (rewritten after every step). The exit code is 1
when any check failed, 0 otherwise. The script never deletes Compose volumes; for a clean
state, run ``docker compose -f compose/docker-compose.yaml --profile serving down -v``
yourself first (see docs/e2e.md).

MLflow runs with a login. The script reads the service login from ``compose/.env``
(``scripts/compose_env.py`` rules) and hands it only to its own MLflow client and, through
``MLFLOW_TRACKING_USERNAME`` / ``MLFLOW_TRACKING_PASSWORD`` in the environment, to the host
processes it starts. The values of ``compose/.env`` are not passed to ``docker compose``,
which reads the file itself.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

REPO = Path(__file__).resolve().parents[1]
COMPOSE_FILE = REPO / "compose" / "docker-compose.yaml"
ENV_FILE = REPO / "compose" / ".env"
ENV_TEMPLATE = REPO / "compose" / ".env.example"
PROJECT = "mlops"
PIPELINE_MONTHS = ("2023-09", "2023-10", "2023-11", "2023-12", "2024-01")
INITIAL_BATCH = "2023-12"
SECOND_BATCH = "2024-01"
PARITY_MONTH = "2024-01"
MODEL_API_CONTAINER = "mlops-model-api-1"
MLFLOW_CONTAINER = "mlops-mlflow-1"
CORE_SERVICES = ("postgres", "seaweedfs", "mlflow")
ONE_SHOT_SERVICES = ("check-config", "create-buckets", "mlflow-init-users")
REFERENCE_BUCKET_STAGE = "reference"
REQUEST_FIELDS = (
    "pickup_datetime",
    "PULocationID",
    "DOLocationID",
    "trip_distance",
    "VendorID",
    "passenger_count",
    "RatecodeID",
    "trip_type",
)
OPTIONAL_REQUEST_FIELDS = ("passenger_count", "RatecodeID", "trip_type")
PREDICT_ENDPOINT = "/v1/predict"
LATENCY_METRIC = "model_api_http_request_duration_seconds"
STEPS = (
    "stack",
    "build-trainer",
    "pipeline",
    "s3-parity",
    "train-initial",
    "bootstrap",
    "train-second",
    "build-api",
    "serve",
    "parity",
    "latency",
    "reproducibility",
    "drills",
    "restore",
)


# =========================================================================== pure helpers
def utc_now() -> str:
    """Current UTC time, ISO 8601 with milliseconds."""
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def rel(path: Path) -> str:
    """``path`` relative to the repository when it lies inside it (POSIX separators)."""
    resolved = Path(path).resolve()
    return resolved.relative_to(REPO).as_posix() if resolved.is_relative_to(REPO) else str(path)


def _load_compose_env() -> ModuleType:
    path = Path(__file__).resolve().parent / "compose_env.py"
    spec = importlib.util.spec_from_file_location("_compose_env", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


compose_env = _load_compose_env()


def parse_env_file(text: str) -> dict[str, str]:
    """Values of a Compose env file (rules of ``scripts/compose_env.py``)."""
    return compose_env.parse_env_text(text)


def reference_keys(model: str, version: str) -> tuple[str, str]:
    """Keys of a version's reference data in stage ``reference`` (brief section 3.3)."""
    prefix = f"{model}/v{version}"
    return f"{prefix}/reference.parquet", f"{prefix}/reference_meta.json"


def one_shot_exit_codes(ps_lines: Iterable[str]) -> dict[str, int | None]:
    """Exit codes of the one-shot services from ``docker compose ps -a --format json`` lines."""
    codes: dict[str, int | None] = dict.fromkeys(ONE_SHOT_SERVICES)
    for line in ps_lines:
        line = line.strip()
        if not line.startswith("{"):
            continue
        item = json.loads(line)
        if item.get("Service") in codes:
            codes[item["Service"]] = item.get("ExitCode")
    return codes


def select_steps(
    requested: Sequence[str] | None, skipped: Sequence[str], done: Iterable[str]
) -> list[str]:
    """Steps to run, in canonical order: requested (default all) minus skipped and done."""
    unknown = (set(requested or ()) | set(skipped)) - set(STEPS)
    if unknown:
        raise ValueError(f"unknown step(s): {sorted(unknown)}; known: {', '.join(STEPS)}")
    wanted = set(requested) if requested else set(STEPS)
    excluded = set(skipped) | set(done)
    return [s for s in STEPS if s in wanted and s not in excluded]


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile ``q`` in [0, 100] (numpy's default method)."""
    if not values:
        raise ValueError("no values")
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100.0
    low = math.floor(pos)
    high = math.ceil(pos)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def latency_summary(seconds: Sequence[float]) -> dict[str, float]:
    """Client-side latency statistics in milliseconds."""
    ms = [s * 1000.0 for s in seconds]
    return {
        "n": len(ms),
        "mean_ms": statistics.fmean(ms),
        "p50_ms": percentile(ms, 50),
        "p95_ms": percentile(ms, 95),
        "p99_ms": percentile(ms, 99),
        "min_ms": min(ms),
        "max_ms": max(ms),
    }


def histogram_totals(metrics_text: str, metric: str, endpoint: str) -> tuple[float, float]:
    """``(sum, count)`` of a Prometheus histogram for one ``endpoint`` label (all methods)."""
    total_sum = total_count = 0.0
    label = f'endpoint="{endpoint}"'
    for line in metrics_text.splitlines():
        if line.startswith("#") or label not in line:
            continue
        name, _, rest = line.partition("{")
        value = float(rest.rsplit(" ", 1)[1])
        if name == f"{metric}_sum":
            total_sum += value
        elif name == f"{metric}_count":
            total_count += value
    return total_sum, total_count


def prediction_log_records(lines: Iterable[str], prefix: str) -> dict[tuple[str, int], float]:
    """``(request_id, trip_index) -> prediction_raw`` of the prediction-log lines whose
    request id starts with ``prefix`` (other lines, including non-JSON ones, are ignored)."""
    found: dict[tuple[str, int], float] = {}
    for line in lines:
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        request_id = str(record.get("request_id", ""))
        if "prediction_raw" in record and request_id.startswith(prefix):
            found[(request_id, int(record["trip_index"]))] = float(record["prediction_raw"])
    return found


def compare_predictions(
    api: Sequence[float], offline: Sequence[float], threshold: float = 1e-9
) -> dict[str, Any]:
    """Maximum absolute difference and how many pairs differ by more than ``threshold``."""
    if len(api) != len(offline):
        raise ValueError(f"length mismatch: {len(api)} API vs {len(offline)} offline")
    diffs = [abs(a - b) for a, b in zip(api, offline, strict=True)]
    return {
        "n": len(diffs),
        "max_abs_diff": max(diffs) if diffs else 0.0,
        "n_above_threshold": sum(d > threshold for d in diffs),
        "threshold": threshold,
        "n_identical": sum(d == 0.0 for d in diffs),
    }


def mean_absolute_error(truth: Sequence[float], predicted: Sequence[float]) -> float:
    """MAE of two equally long sequences."""
    if len(truth) != len(predicted) or not truth:
        raise ValueError("need two non-empty sequences of equal length")
    return statistics.fmean(abs(t - p) for t, p in zip(truth, predicted, strict=True))


def relative_difference(reference: float, value: float) -> float:
    """``(value - reference) / |reference|`` (0 when both are equal)."""
    if value == reference:
        return 0.0
    return math.inf if reference == 0 else (value - reference) / abs(reference)


def compare_with_reference(
    summary: Mapping[str, Any], reference: Mapping[str, Any], tolerance: float = 0.01
) -> dict[str, Any]:
    """Container training summary vs a host reference: metrics, K* and booster hashes.

    The ``booster_sha256`` values of both summaries are ``common.lineage.model_text_sha256``
    (line endings normalised), so a Windows host and a Linux container give the same hash for
    the same model. A reference summary recorded before that change holds the hash of the raw
    bytes; it must be re-recorded, otherwise a Windows reference differs by its CRLF bytes.
    """
    rows: dict[str, dict[str, Any]] = {}
    for model in ("challenger", "variant_b", "b0"):
        for metric in ("mae", "rmse"):
            ref = reference["metrics"][model][metric]
            new = summary["metrics"][model][metric]
            rows[f"{model}.{metric}"] = {
                "host": ref,
                "container": new,
                "abs_diff": new - ref,
                "rel_diff": relative_difference(ref, new),
                "identical": new == ref,
            }
    boosters = {
        v: {
            "host": reference["booster_sha256"][v],
            "container": summary["booster_sha256"][v],
            "identical": reference["booster_sha256"][v] == summary["booster_sha256"][v],
        }
        for v in ("a", "b")
        if v in summary.get("booster_sha256", {})
    }
    trees = {
        v: {"host": reference["n_trees"][v], "container": summary["n_trees"][v]}
        for v in ("a", "b")
        if v in summary.get("n_trees", {})
    }
    return {
        "metrics": rows,
        "all_metrics_identical": all(r["identical"] for r in rows.values()),
        "max_abs_rel_diff": max(abs(r["rel_diff"]) for r in rows.values()),
        "within_tolerance": all(abs(r["rel_diff"]) <= tolerance for r in rows.values()),
        "tolerance": tolerance,
        "booster_sha256": boosters,
        "booster_hash_basis": "lf-normalised model text",
        "n_trees": trees,
        "boosters_identical": (
            all(b["identical"] for b in boosters.values()) if boosters else None
        ),
    }


#: Lineage keys that differ by design when the initial version was reused from an earlier run
#: of the chain at another commit: the retrain then shows that the newer code gives the same
#: numbers (the metric comparison still decides).
CODE_LINEAGE_KEYS = (
    "git_commit",
    "source_sha256",
    "lock_hash",
    "training_config_sha256",
    "git_dirty",
)
EXPECTED_MISMATCH_KINDS = ("dvc_md5_only", "reused_version_from_other_commit")


def code_mismatch_kind(key: str, reused_existing_version: bool) -> str:
    """Kind of a non-data lineage mismatch (see :data:`CODE_LINEAGE_KEYS`)."""
    if reused_existing_version and key in CODE_LINEAGE_KEYS:
        return "reused_version_from_other_commit"
    return "unexpected"


def data_hash_mismatch_kind(recorded: Mapping[str, Any], current: Mapping[str, Any]) -> str:
    """Classify a ``data_hashes`` lineage mismatch.

    ``"none"`` when equal; ``"dvc_md5_only"`` when every month has the same sha256, rows and
    version and only ``dvc_md5`` differs (the S3 copy is ingested without DVC); ``"content"``
    otherwise.
    """
    if recorded == current:
        return "none"
    if set(recorded) != set(current):
        return "content"
    for month, rec in recorded.items():
        cur = current[month]
        for key in set(rec) | set(cur):
            if key != "dvc_md5" and rec.get(key) != cur.get(key):
                return "content"
    return "dvc_md5_only"


def frame_difference(left: Any, right: Any, float_rel_tol: float = 1e-12) -> dict[str, Any]:
    """Compare two DataFrames: shape, column order, dtypes and values (NaN == NaN).

    ``equal`` means bit-identical. ``equal_within_tolerance`` also accepts float columns whose
    largest relative difference is at most ``float_rel_tol`` (last-bit differences of the C
    library between Windows and Linux); every other column must still be identical.
    """
    import numpy as np

    result: dict[str, Any] = {
        "rows": [len(left), len(right)],
        "columns_equal": list(left.columns) == list(right.columns),
        "dtype_mismatches": {},
        "differing_cells": None,
        "differing_columns": {},
        "equal": False,
        "equal_within_tolerance": False,
    }
    if not result["columns_equal"] or len(left) != len(right):
        return result
    within = True
    for col in left.columns:
        a, b = left[col].reset_index(drop=True), right[col].reset_index(drop=True)
        if str(a.dtype) != str(b.dtype):
            result["dtype_mismatches"][col] = [str(a.dtype), str(b.dtype)]
            within = False
            continue
        same = (a == b).fillna(False).astype(bool) | (a.isna() & b.isna())
        n_diff = int((~same).sum())
        if not n_diff:
            continue
        info: dict[str, Any] = {"cells": n_diff}
        if a.dtype.kind == "f":
            x, y = a.to_numpy()[~same.to_numpy()], b.to_numpy()[~same.to_numpy()]
            with np.errstate(divide="ignore", invalid="ignore"):
                rel = np.abs(x - y) / np.maximum(np.abs(x), np.abs(y))
            info["max_abs_diff"] = float(np.nanmax(np.abs(x - y)))
            info["max_rel_diff"] = float(np.nanmax(rel)) if np.isfinite(rel).any() else math.inf
            within = within and info["max_rel_diff"] <= float_rel_tol
        else:
            within = False
        result["differing_columns"][col] = info
    result["differing_cells"] = sum(c["cells"] for c in result["differing_columns"].values())
    result["equal"] = not result["dtype_mismatches"] and result["differing_cells"] == 0
    result["equal_within_tolerance"] = within
    return result


def is_missing(value: Any) -> bool:
    """True for ``None``, ``pandas.NA``, ``NaT`` and float NaN."""
    import pandas as pd

    return value is None or (pd.api.types.is_scalar(value) and bool(pd.isna(value)))


def trip_request(record: Mapping[str, Any]) -> dict[str, Any]:
    """JSON body fields of one trip from canonical raw values (missing optionals -> None)."""
    out: dict[str, Any] = {}
    for name in REQUEST_FIELDS:
        value = record.get(name)
        if is_missing(value):
            if name in OPTIONAL_REQUEST_FIELDS:
                out[name] = None
                continue
            raise ValueError(f"required field {name} is missing")
        if name == "pickup_datetime":
            out[name] = value.isoformat() if hasattr(value, "isoformat") else str(value)
        elif name == "trip_distance":
            out[name] = float(value)
        else:
            out[name] = int(value)
    return out


def batches(items: Sequence[Any], size: int) -> list[Sequence[Any]]:
    """Consecutive chunks of at most ``size`` items."""
    return [items[i : i + size] for i in range(0, len(items), size)]


# =========================================================================== report
@dataclass
class Check:
    """One pass/fail check of a step."""

    name: str
    passed: bool
    detail: Any = None


@dataclass
class StepResult:
    """Outcome of one step."""

    name: str
    status: str = "running"
    started_at: str = field(default_factory=utc_now)
    finished_at: str | None = None
    duration_s: float | None = None
    checks: list[Check] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def check(self, name: str, passed: bool, detail: Any = None) -> bool:
        """Record a check and return its outcome."""
        self.checks.append(Check(name, bool(passed), detail))
        return bool(passed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_s": self.duration_s,
            "checks": [
                {"name": c.name, "passed": c.passed, "detail": c.detail} for c in self.checks
            ],
            "data": self.data,
            "error": self.error,
        }


class Report:
    """The JSON report, rewritten after every step."""

    def __init__(self, path: Path, content: dict[str, Any]) -> None:
        self.path = path
        self.content = content

    @classmethod
    def new(cls, out_dir: Path, meta: dict[str, Any]) -> Report:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        path = out_dir / f"e2e-{stamp}.json"
        return cls(path, {"report": rel(path), **meta, "steps": {}})

    @classmethod
    def load(cls, path: Path) -> Report:
        return cls(path, json.loads(path.read_text(encoding="utf-8")))

    def step_data(self, name: str) -> dict[str, Any]:
        return self.content["steps"].get(name, {}).get("data", {})

    def passed_steps(self) -> list[str]:
        return [n for n, s in self.content["steps"].items() if s.get("status") == "passed"]

    def save(self, result: StepResult | None = None) -> None:
        if result is not None:
            self.content["steps"][result.name] = result.to_dict()
        statuses = [s["status"] for s in self.content["steps"].values()]
        self.content["overall"] = "failed" if "failed" in statuses else "passed"
        self.content["updated_at"] = utc_now()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.content, indent=2, default=str, allow_nan=True)
        self.path.write_text(text + "\n", encoding="utf-8")


# =========================================================================== process helpers
@dataclass
class Context:
    """Run-wide settings."""

    mirror: Path | None
    out_dir: Path
    reference_path: Path
    git_commit: str
    version_tag: str
    seed: int
    parity_n: int
    latency_n: int
    warmup_n: int
    api_url: str
    mlflow_url: str
    s3_url: str
    env: dict[str, str]
    report: Report
    compose_env: dict[str, str] = field(default_factory=dict)
    log: Callable[[str], None] = print


def run(
    args: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    timeout: float | None = None,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run a command and capture text output (UTF-8)."""
    full_env = {**os.environ, **(env or {})}
    result = subprocess.run(
        list(args),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=full_env,
        timeout=timeout,
        check=False,
        cwd=REPO,
    )
    if check and result.returncode != 0:
        raise RuntimeError(
            f"command failed ({result.returncode}): {' '.join(args)}\n{result.stderr[-2000:]}"
        )
    return result


def compose(ctx: Context, *args: str, profiles: Sequence[str] = (), **kw: Any) -> Any:
    """``docker compose -f compose/docker-compose.yaml [--profile p] ...``."""
    cmd = ["docker", "compose", "-f", str(COMPOSE_FILE)]
    for p in profiles:
        cmd += ["--profile", p]
    # Only the build/version overrides: Compose reads compose/.env itself, and a value read
    # differently here must never override what Compose reads.
    env = {**ctx.compose_env, **kw.pop("env", {})}
    return run([*cmd, *args], env=env, **kw)


def trainer(ctx: Context, *cli: str, volumes: Sequence[str] = (), timeout: float = 3600) -> Any:
    """One-off ``mlops ...`` run in the trainer container (``docker compose run --rm``)."""
    mounts: list[str] = []
    for v in volumes:
        mounts += ["-v", v]
    return compose(ctx, "run", "--rm", "-T", *mounts, "trainer", *cli, timeout=timeout)


def json_stdout(result: subprocess.CompletedProcess[str]) -> Any:
    """Parse the JSON document printed on stdout.

    MLflow prints "View run ... at: <url>" lines on stdout around the CLI's JSON, so the
    document starts at the first line that begins with ``{`` and ends where it is complete.
    """
    return first_json_document(result.stdout, result.stderr)


def first_json_document(text: str, context: str = "") -> Any:
    """The first JSON object in ``text`` that starts at the beginning of a line."""
    offset = 0
    for line in text.splitlines(keepends=True):
        if line.startswith("{"):
            obj, _ = json.JSONDecoder().raw_decode(text[offset:])
            return obj
        offset += len(line)
    raise ValueError(f"no JSON document on stdout: {context[-1500:]}")


def inspect(name: str, fmt: str) -> str:
    """``docker inspect --format fmt name`` (empty string when the object does not exist)."""
    result = run(["docker", "inspect", "--format", fmt, name])
    return result.stdout.strip() if result.returncode == 0 else ""


def image_facts(image: str) -> dict[str, Any]:
    """Id, content size (bytes), revision label and the size shown by ``docker images``."""
    raw = inspect(image, "{{json .}}")
    if not raw:
        return {"image": image, "exists": False}
    info = json.loads(raw)
    listed = run(["docker", "image", "ls", image, "--format", "{{.Size}}"]).stdout.strip()
    return {
        "image": image,
        "exists": True,
        "id": info.get("Id"),
        "created": info.get("Created"),
        "content_size_bytes": info.get("Size"),
        "docker_images_size": listed,
        "revision": (info.get("Config", {}).get("Labels") or {}).get(
            "org.opencontainers.image.revision"
        ),
    }


def http_get(url: str, timeout: float = 5.0) -> tuple[int | None, Any]:
    """Status code and JSON (or text) body; ``(None, error text)`` on a connection error."""
    import requests

    try:
        resp = requests.get(url, timeout=timeout)
    except requests.RequestException as exc:
        return None, f"{type(exc).__name__}: {exc}"[:300]
    try:
        return resp.status_code, resp.json()
    except ValueError:
        return resp.status_code, resp.text[:300]


def wait_until(
    predicate: Callable[[], bool], timeout: float, interval: float = 0.25
) -> float | None:
    """Seconds until ``predicate()`` is true, or ``None`` after ``timeout``."""
    start = time.monotonic()
    while True:
        if predicate():
            return time.monotonic() - start
        if time.monotonic() - start > timeout:
            return None
        time.sleep(interval)


def container_health(name: str) -> str:
    """Health status (or plain state when the container has no health check)."""
    return inspect(
        name, "{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}"
    )


def wait_healthy(names: Sequence[str], timeout: float) -> dict[str, str]:
    """Wait until every container is healthy; return the final status of each."""
    wait_until(lambda: all(container_health(n) == "healthy" for n in names), timeout, 1.0)
    return {n: container_health(n) for n in names}


def container_stats(name: str) -> dict[str, Any]:
    """One ``docker stats --no-stream`` reading of a container."""
    out = run(["docker", "stats", "--no-stream", "--format", "{{json .}}", name]).stdout.strip()
    if not out:
        return {}
    row = json.loads(out.splitlines()[0])
    return {"mem_usage": row.get("MemUsage"), "cpu_perc": row.get("CPUPerc")}


def load_script(name: str) -> ModuleType:
    """Import ``scripts/<name>.py`` as a module."""
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_e2e_{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def s3_store(ctx: Context) -> Any:
    """DataStore on the Compose S3 gateway, seen from the host."""
    from mlops_framework.common.config import STAGES, load_base_config
    from mlops_framework.common.storage import DataStore

    buckets = load_base_config().storage.s3.buckets
    return DataStore.s3(
        {s: buckets.for_stage(s) for s in STAGES},
        endpoint_url=ctx.s3_url,
        region=ctx.env.get("S3_REGION", "us-east-1"),
        key=ctx.env["S3_ACCESS_KEY_ID"],
        secret=ctx.env["S3_SECRET_ACCESS_KEY"],
    )


def mlflow_client(ctx: Context) -> Any:
    from mlops_framework.common.mlflow_env import prepare_mlflow_client_env

    prepare_mlflow_client_env()
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(ctx.mlflow_url)
    return MlflowClient()


# =========================================================================== footprint
class FootprintSampler:
    """Samples ``docker stats`` of the project in a thread (functions of measure_footprint)."""

    def __init__(self, interval: float = 5.0, project: str = PROJECT) -> None:
        self.fp = load_script("measure_footprint")
        self.interval = interval
        self.project = project
        self.samples: list[Any] = []
        self.services: dict[str, str] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="footprint", daemon=True)
        self._start = 0.0
        self.started_at = ""

    def __enter__(self) -> FootprintSampler:
        self._start = time.monotonic()
        self.started_at = utc_now()
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(60)

    def _loop(self) -> None:
        while not self._stop.is_set():
            t = round(time.monotonic() - self._start, 2)
            current = self.fp.running_containers(self.project, [])
            self.services.update(current)
            self.samples.extend(self.fp.sample_once(sorted(current), t))
            self._stop.wait(max(0.0, self.interval - (time.monotonic() - self._start - t)))

    def write(self, out_dir: Path, label: str) -> tuple[dict[str, Any], Path]:
        """Write the report in measure_footprint's format; return it and its JSON path."""
        report = {
            "label": label,
            "started_at": self.started_at,
            "finished_at": utc_now(),
            "host": self.fp.host_info(),
            "settings": {
                "project": self.project,
                "extra": [],
                "duration_s": round(time.monotonic() - self._start, 1),
                "interval_s": self.interval,
                "elapsed_s": round(time.monotonic() - self._start, 1),
                "source": "docker stats --no-stream (scripts/measure_footprint.py functions, "
                "sampled for the whole training container run)",
            },
            "summary": self.fp.summarise(self.samples, self.services),
        }
        stem = f"footprint-{label}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{stem}.json"
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (out_dir / f"{stem}.md").write_text(self.fp.to_markdown(report), encoding="utf-8")
        return report, path


# =========================================================================== steps
def step_stack(ctx: Context, r: StepResult) -> None:
    created = False
    if not ENV_FILE.exists():
        ENV_FILE.write_text(ENV_TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8")
        ctx.env.update(parse_env_file(ENV_FILE.read_text(encoding="utf-8")))
        created = True
    r.data["env_file_created_from_template"] = created
    started = time.monotonic()
    res = compose(ctx, "up", "-d", "--wait", timeout=900)
    r.data["up_seconds"] = round(time.monotonic() - started, 1)
    r.check("compose_up_core", res.returncode == 0, res.stderr[-800:] if res.returncode else None)
    names = [f"{PROJECT}-{s}-1" for s in CORE_SERVICES]
    health = wait_healthy(names, 300)
    r.data["health"] = health
    r.check("all_healthy", all(v == "healthy" for v in health.values()), health)
    # `up --wait` returns once mlflow-init-users has started, not when it has finished.
    waited = run(["docker", "wait", f"{PROJECT}-mlflow-init-users-1"], timeout=300)
    r.data["mlflow_init_users_wait"] = waited.stdout.strip() or waited.stderr.strip()[-200:]
    ps = compose(ctx, "ps", "-a", "--format", "json", *ONE_SHOT_SERVICES, timeout=60)
    codes = one_shot_exit_codes(ps.stdout.splitlines())
    r.data["one_shot_exit_codes"] = codes
    r.check("one_shot_jobs_exit_0", all(c == 0 for c in codes.values()), codes)
    users = compose(ctx, "logs", "--no-log-prefix", "mlflow-init-users", timeout=60)
    summaries = [x for x in users.stdout.splitlines() if x.startswith("{")]
    r.data["mlflow_init_users"] = json.loads(summaries[-1]) if summaries else None
    r.data["versions"] = {
        "docker": run(["docker", "version", "--format", "{{.Server.Version}}"]).stdout.strip(),
        "compose": run(["docker", "compose", "version", "--short"]).stdout.strip(),
        "mlflow_image": image_facts("mlops-mlflow:3.18.0").get("id"),
    }


def _build(ctx: Context, r: StepResult, service: str, image: str, profiles: list[str]) -> None:
    started = time.monotonic()
    res = compose(ctx, "build", service, profiles=profiles, timeout=3600)
    r.data["build_seconds"] = round(time.monotonic() - started, 1)
    r.data["cached_layers"] = res.stdout.count("CACHED") + res.stderr.count("CACHED")
    r.check("build_ok", res.returncode == 0, res.stderr[-1500:] if res.returncode else None)
    facts = image_facts(image)
    r.data["image"] = facts
    r.check("revision_is_head", facts.get("revision") == ctx.git_commit, facts.get("revision"))


def step_build_trainer(ctx: Context, r: StepResult) -> None:
    _build(ctx, r, "trainer", f"mlops-training:{ctx.version_tag}", ["jobs"])


def step_pipeline(ctx: Context, r: StepResult) -> None:
    if ctx.mirror is None or not (ctx.mirror / "trip-data").is_dir():
        r.check("mirror_available", False, f"--mirror {ctx.mirror} has no trip-data/ folder")
        return
    first, last = PIPELINE_MONTHS[0], PIPELINE_MONTHS[-1]
    mount = f"{ctx.mirror}:/mirror:ro"
    t0 = time.monotonic()
    ing = trainer(
        ctx,
        "--log-level",
        "WARNING",
        "ingestion",
        "ingest",
        "--from",
        first,
        "--to",
        last,
        "--source",
        "/mirror",
        "--no-dvc",
        "--json",
        volumes=[mount],
    )
    r.data["ingest_seconds"] = round(time.monotonic() - t0, 1)
    r.check("ingest_exit_0", ing.returncode == 0, ing.stderr[-800:] if ing.returncode else None)
    if ing.returncode == 0:
        months = json_stdout(ing)["months"]
        r.data["ingest"] = [
            {k: m.get(k) for k in ("month", "status", "version", "rows")} for m in months
        ]
    t0 = time.monotonic()
    val = trainer(ctx, "--log-level", "WARNING", "validation", "run", "--from", first, "--to", last)
    r.data["validation_seconds"] = round(time.monotonic() - t0, 1)
    r.data["validation_table"] = val.stdout.strip().splitlines()
    r.check("validation_exit_0", val.returncode == 0, val.stderr[-800:] if val.returncode else None)
    t0 = time.monotonic()
    feat = trainer(
        ctx, "--log-level", "WARNING", "features", "build", "--from", first, "--to", last
    )
    r.data["features_seconds"] = round(time.monotonic() - t0, 1)
    r.check(
        "features_exit_0", feat.returncode == 0, feat.stderr[-800:] if feat.returncode else None
    )
    r.data["features"] = [json.loads(x) for x in feat.stdout.splitlines() if x.startswith("{")]
    r.check("features_all_months", len(r.data["features"]) == len(PIPELINE_MONTHS))


def step_s3_parity(ctx: Context, r: StepResult) -> None:
    import pandas as pd

    from mlops_framework.common.storage import DataStore, raw_key
    from mlops_framework.features.pipeline import features_key

    s3 = s3_store(ctx)
    # The host's stored data; a git worktree has none and names the main checkout's here.
    local = DataStore.local(os.environ.get("MLOPS_STORAGE_ROOT") or REPO / "data")
    rows = []
    for month in PIPELINE_MONTHS:
        key = raw_key(month)
        s3_sha = s3.sha256("raw", key)
        local_sha = sha256_path(Path(local.path("raw", key)))
        val = frame_difference(
            s3.read_parquet("validated", key), pd.read_parquet(local.path("validated", key))
        )
        feat = frame_difference(
            s3.read_parquet("features", features_key(month)),
            pd.read_parquet(local.path("features", features_key(month))),
        )
        row = {
            "month": month,
            "raw_sha256_s3": s3_sha,
            "raw_sha256_local": local_sha,
            "raw_sha256_equal": s3_sha == local_sha,
            "validated": val,
            "features": feat,
        }
        rows.append(row)
        r.check(f"raw_sha256_{month}", row["raw_sha256_equal"], s3_sha[:16])
        r.check(f"features_equal_{month}", feat["equal_within_tolerance"], feat)
        r.check(f"validated_equal_{month}", val["equal_within_tolerance"], val)
    r.data["months"] = rows


def _train(ctx: Context, r: StepResult, batch: str) -> dict[str, Any] | None:
    started_at = utc_now()
    t0 = time.monotonic()
    res = trainer(ctx, "training", "run", "--batch", batch, "--seed", str(ctx.seed), timeout=7200)
    r.data["container_wall_s"] = round(time.monotonic() - t0, 1)
    r.data["started_at"] = started_at
    log_path = ctx.out_dir / f"train-{batch}-stderr.txt"
    log_path.write_text(res.stderr[-200_000:], encoding="utf-8")
    r.data["stderr_log"] = rel(log_path)
    if not r.check(
        "training_exit_0", res.returncode == 0, res.stderr[-1500:] if res.returncode else None
    ):
        return None
    summary = json_stdout(res)
    path = ctx.out_dir / f"train-{batch}-summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    r.data["summary_file"] = rel(path)
    r.data.update(
        {
            "run_id": summary["run_id"],
            "registered_version": summary["registered_version"],
            "champion_version": summary["champion_version"],
            "gate": summary["gate"],
            "metrics_main": {
                m: {k: summary["metrics"][m][k] for k in ("mae", "rmse")}
                for m in ("challenger", "variant_b", "b0")
            }
            | (
                {"champion": {k: summary["metrics"]["champion"][k] for k in ("mae", "rmse")}}
                if summary["metrics"].get("champion")
                else {}
            ),
            "n_trees": summary["n_trees"],
            "booster_sha256": summary["booster_sha256"],
            "cost": summary["cost"],
            "lineage": {k: v for k, v in summary["lineage"].items() if k != "data_hashes"},
        }
    )
    return summary


def _train_with_footprint(ctx: Context, r: StepResult, batch: str) -> dict[str, Any] | None:
    """Train ``batch`` in the container while the whole project is sampled (PR13)."""
    with FootprintSampler() as sampler:
        summary = _train(ctx, r, batch)
    fp_report, fp_path = sampler.write(ctx.out_dir, f"train-{batch}")
    totals = fp_report["summary"]["totals"]
    trainer_rows = {
        k: v for k, v in fp_report["summary"]["containers"].items() if v["service"] == "trainer"
    }
    r.data["footprint"] = {
        "file": rel(fp_path),
        "totals": totals,
        "trainer": trainer_rows,
        "mem_total_peak_gib": round(totals["mem_peak_mib"] / 1024, 3),
        "cpu_mean_cores": round(totals["cpu_mean_pct"] / 100, 3),
    }
    r.check("footprint_trainer_sampled", bool(trainer_rows), list(trainer_rows))
    r.check("pr13_memory_le_12gib", totals["mem_peak_mib"] <= 12 * 1024, totals["mem_peak_mib"])
    r.check("pr13_cpu_mean_le_4_cores", totals["cpu_mean_pct"] <= 400, totals["cpu_mean_pct"])
    return summary


def _registered_initial(client: Any, name: str, seed: int) -> Any | None:
    """The registered version trained on the initial batch with ``seed``, if there is one."""
    try:
        versions = client.search_model_versions(f"name='{name}'")
    except Exception:  # the registered model does not exist yet
        return None
    matches = [
        v
        for v in versions
        if v.tags.get("batch") == INITIAL_BATCH and v.tags.get("seed") == str(seed)
    ]
    return min(matches, key=lambda v: int(v.version)) if matches else None


def summary_from_run(metrics: Mapping[str, float], params: Mapping[str, str]) -> dict[str, Any]:
    """Summary-shaped metrics (as printed by ``mlops training run``) from a logged parent run."""
    return {
        "metrics": {
            "challenger": {"mae": metrics["val_mae"], "rmse": metrics["val_rmse"]},
            "variant_b": {
                "mae": metrics["variant_b_val_mae"],
                "rmse": metrics["variant_b_val_rmse"],
            },
            "b0": {"mae": metrics["b0_val_mae"], "rmse": metrics["b0_val_rmse"]},
        },
        "n_trees": {"a": int(params["num_trees"])} if "num_trees" in params else {},
        "booster_sha256": {},
    }


def _compare_reference(ctx: Context, r: StepResult, batch: str, summary: dict[str, Any]) -> None:
    if not ctx.reference_path.is_file():
        r.data["host_vs_container"] = f"reference file {rel(ctx.reference_path)} not found"
        return
    ref = json.loads(ctx.reference_path.read_text(encoding="utf-8"))["runs"].get(batch)
    if not ref:
        r.data["host_vs_container"] = f"no reference for batch {batch}"
        return
    cmp = compare_with_reference(summary, ref)
    r.data["host_vs_container"] = cmp
    r.check("pr10_host_vs_container_within_1pct", cmp["within_tolerance"], cmp["max_abs_rel_diff"])
    if "gate" in summary:
        verdict = summary["gate"]["verdict"]
        r.data["host_reference_gate_verdict"] = ref.get("gate_verdict")
        r.check(
            "same_gate_verdict_as_host",
            ref.get("gate_verdict") == verdict,
            {"host": ref.get("gate_verdict"), "container": verdict},
        )


def step_train_initial(ctx: Context, r: StepResult) -> None:
    from mlops_framework.common.config import load_base_config

    client = mlflow_client(ctx)
    names = load_base_config().mlflow
    existing = _registered_initial(client, names.registered_model_name, ctx.seed)
    if existing is not None:
        # A stack that already ran this chain: keep its version instead of training a
        # duplicate that the gate would then compare with itself.
        run = client.get_run(existing.run_id)
        summary = summary_from_run(run.data.metrics, run.data.params)
        r.data.update(
            {
                "reused_existing_version": True,
                "registered_version": str(existing.version),
                "run_id": existing.run_id,
                "gate_verdict_tag": existing.tags.get("gate_verdict"),
                "metrics_main": summary["metrics"],
                "lineage": {k: v for k, v in existing.tags.items() if k != "data_hashes"},
            }
        )
        r.check("existing_version_passed_gate", existing.tags.get("gate_verdict") == "pass")
        _compare_reference(ctx, r, INITIAL_BATCH, summary)
        return
    try:
        champion = client.get_model_version_by_alias(names.registered_model_name, "champion")
    except Exception:  # no model or no alias
        champion = None
    r.data["reused_existing_version"] = False
    if not r.check(
        "no_champion_before", champion is None, None if champion is None else str(champion.version)
    ):
        return
    summary = _train_with_footprint(ctx, r, INITIAL_BATCH)
    if summary is None:
        return
    r.check("gate_passed", summary["gate"]["passed"], summary["gate"]["reasons"])
    r.check("no_champion_in_gate", not summary["gate"]["champion_present"])
    version = summary["registered_version"]
    r.check("registered", version is not None, version)
    if version is not None:
        mv = client.get_model_version_by_alias(names.registered_model_name, "challenger")
        r.check("alias_challenger", str(mv.version) == str(version), str(mv.version))
    _compare_reference(ctx, r, INITIAL_BATCH, summary)


def _initial_version(ctx: Context) -> str | None:
    v = ctx.report.step_data("train-initial").get("registered_version")
    return str(v) if v is not None else None


def step_bootstrap(ctx: Context, r: StepResult) -> None:
    from mlops_framework.common.config import load_base_config

    version = _initial_version(ctx)
    if not r.check("initial_version_known", version is not None):
        return
    client = mlflow_client(ctx)
    name = load_base_config().mlflow.registered_model_name
    try:
        current: str | None = str(client.get_model_version_by_alias(name, "champion").version)
    except Exception:  # alias not set yet
        current = None
    r.data["champion_before"] = current
    cli = ["registry", "bootstrap-champion", "--version", str(version)]
    if current is not None:
        if not r.check("champion_is_initial_version", current == version, current):
            return
        # Same version: the alias does not move; the repeat publishes the reference data.
        cli.append("--force")
        r.data["repeated_with_force"] = True
    res = trainer(ctx, *cli)
    r.check("bootstrap_exit_0", res.returncode == 0, (res.stderr or res.stdout)[-800:])
    if res.returncode == 0:
        r.data["result"] = json_stdout(res)
    store = s3_store(ctx)
    found = {}
    for key in reference_keys(name, version):
        found[key] = store.exists(REFERENCE_BUCKET_STAGE, key)
    r.data["reference_bucket"] = load_base_config().storage.s3.buckets.for_stage(
        REFERENCE_BUCKET_STAGE
    )
    r.data["reference_objects"] = found
    r.check("reference_data_in_bucket", all(found.values()), found)


def step_train_second(ctx: Context, r: StepResult) -> None:
    summary = _train_with_footprint(ctx, r, SECOND_BATCH)
    if summary is None:
        return
    r.check(
        "champion_compared", summary["champion_version"] is not None, summary["champion_version"]
    )
    gate = summary["gate"]
    r.data["gate_verdict"] = gate["verdict"]
    r.data["condition_i"] = next((c for c in gate["conditions"] if c.get("id") == "i"), None)
    _compare_reference(ctx, r, SECOND_BATCH, summary)


def step_build_api(ctx: Context, r: StepResult) -> None:
    _build(ctx, r, "model-api", f"mlops-model-api:{ctx.version_tag}", ["serving"])


def _start_api(ctx: Context, version: str) -> tuple[subprocess.CompletedProcess[str], float]:
    t0 = time.monotonic()
    res = compose(
        ctx,
        "up",
        "-d",
        "--no-deps",
        "--force-recreate",
        "model-api",
        profiles=["serving"],
        env={"MODEL_VERSION": version},
        timeout=300,
    )
    return res, t0


def api_log_events(since: str | None = None) -> list[dict[str, Any]]:
    """Structured service-log events (stderr JSON lines) of the model API container."""
    args = ["docker", "logs", MODEL_API_CONTAINER]
    if since:
        args += ["--since", since]
    res = run(args)
    events = []
    for line in res.stderr.splitlines():
        if line.startswith("{"):
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events


def step_serve(ctx: Context, r: StepResult) -> None:
    version = _initial_version(ctx)
    if not r.check("initial_version_known", version is not None):
        return
    res, t0 = _start_api(ctx, version)
    r.check(
        "compose_up_model_api", res.returncode == 0, res.stderr[-800:] if res.returncode else None
    )
    up_returned = time.monotonic() - t0
    url = ctx.api_url
    ready_after = wait_until(lambda: http_get(f"{url}/ready", 2)[0] == 200, 300, 0.2)
    r.data["seconds_from_up_command_to_ready"] = (
        None if ready_after is None else round(ready_after, 2)
    )
    r.data["seconds_up_command"] = round(up_returned, 2)
    if not r.check("ready", ready_after is not None, http_get(f"{url}/ready")[1]):
        return
    started = inspect(MODEL_API_CONTAINER, "{{.State.StartedAt}}")
    loaded = next((e for e in api_log_events() if e.get("msg") == "model loaded"), {})
    r.data["container_started_at"] = started
    r.data["model_loaded_event"] = loaded
    if started and loaded.get("ts"):
        start_dt = datetime.fromisoformat(started[:26].rstrip("Z") + "+00:00")
        loaded_dt = datetime.fromisoformat(loaded["ts"])
        r.data["seconds_container_start_to_model_loaded"] = round(
            (loaded_dt - start_dt).total_seconds(), 3
        )
    r.data["model_load_seconds"] = loaded.get("load_seconds")
    r.data["version_endpoint"] = http_get(f"{url}/version")[1]
    r.data["image"] = image_facts(f"mlops-model-api:{ctx.version_tag}")
    time.sleep(3)
    r.data["memory_after_ready"] = container_stats(MODEL_API_CONTAINER)
    served = (
        r.data["version_endpoint"].get("model", {})
        if isinstance(r.data["version_endpoint"], dict)
        else {}
    )
    r.check("serves_initial_version", str(served.get("version")) == version, served)


def _evaluation_sample(ctx: Context) -> tuple[Any, Any]:
    """Seeded sample of the evaluation population: raw request fields and stored features."""
    import numpy as np

    from mlops_framework.common.config import load_data_contract
    from mlops_framework.common.rules import apply_record_rules
    from mlops_framework.common.schema import enforce_schema
    from mlops_framework.common.storage import raw_key
    from mlops_framework.features.pipeline import features_key

    store = s3_store(ctx)
    contract = load_data_contract()
    canonical = enforce_schema(store.read_parquet("validated", raw_key(PARITY_MONTH))).frame
    kept = apply_record_rules(
        canonical,
        PARITY_MONTH,
        contract.record_rules,
        tuple(contract.columns.duplicate_key),
    ).reset_index(drop=True)
    features = store.read_parquet("features", features_key(PARITY_MONTH))
    if len(kept) != len(features):
        raise RuntimeError(f"{len(kept)} retained raw rows vs {len(features)} feature rows")
    pickup = kept["lpep_pickup_datetime"].astype("datetime64[us]")
    if not (
        pickup.to_numpy() == features["pickup_datetime"].astype("datetime64[us]").to_numpy()
    ).all():
        raise RuntimeError("retained raw rows and feature rows are not aligned")
    rng = np.random.default_rng(ctx.seed)
    idx = np.sort(rng.choice(len(kept), size=min(ctx.parity_n, len(kept)), replace=False))
    raw = kept.iloc[idx].rename(columns={"lpep_pickup_datetime": "pickup_datetime"})
    return raw.reset_index(drop=True), features.iloc[idx].reset_index(drop=True)


def step_parity(ctx: Context, r: StepResult) -> None:
    import mlflow.pyfunc
    import requests

    from mlops_framework.features import MODEL_INPUTS_A, TARGET

    version = _initial_version(ctx)
    if not r.check("initial_version_known", version is not None):
        return
    raw, feats = _evaluation_sample(ctx)
    trips = [trip_request(rec) for rec in raw.to_dict(orient="records")]
    prefix = f"parity-{datetime.now(UTC).strftime('%H%M%S')}-"
    session = requests.Session()
    since = utc_now()
    responses = []
    for i, chunk in enumerate(batches(trips, 100)):
        resp = session.post(
            f"{ctx.api_url}{PREDICT_ENDPOINT}",
            json={"trips": list(chunk)},
            headers={"X-Request-ID": f"{prefix}{i:04d}"},
            timeout=60,
        )
        responses.append(resp.status_code)
        if resp.status_code != 200:
            r.check(
                "all_requests_200",
                False,
                {"batch": i, "status": resp.status_code, "body": resp.text[:500]},
            )
            return
    r.check("all_requests_200", True, len(responses))
    time.sleep(2)  # the prediction log is written by a background thread
    logs = run(["docker", "logs", "--since", since, MODEL_API_CONTAINER]).stdout.splitlines()
    records = prediction_log_records(logs, prefix)
    api_raw = [records.get((f"{prefix}{i // 100:04d}", i % 100)) for i in range(len(trips))]
    missing = sum(v is None for v in api_raw)
    if not r.check("prediction_log_complete", missing == 0, {"missing": missing}):
        return
    client = mlflow_client(ctx)
    from mlops_framework.common.config import load_base_config

    name = load_base_config().mlflow.registered_model_name
    client.get_model_version(name, version)
    model = mlflow.pyfunc.load_model(f"models:/{name}/{version}")
    offline = [float(x) for x in model.predict(feats.loc[:, list(MODEL_INPUTS_A)])]
    cmp = compare_predictions([float(v) for v in api_raw], offline)  # type: ignore[arg-type]
    truth = feats[TARGET].astype("float64").tolist()
    clipped = [min(max(v, 1.0), 60.0) for v in api_raw]  # type: ignore[type-var]
    r.data.update(
        {
            "month": PARITY_MONTH,
            "n_trips": len(trips),
            "seed": ctx.seed,
            "batch_size": 100,
            "raw_vs_offline": cmp,
            "mae_api_clipped_vs_true": mean_absolute_error(truth, clipped),
            "mae_api_raw_vs_true": mean_absolute_error(truth, api_raw),  # type: ignore[arg-type]
            "mae_offline_raw_vs_true": mean_absolute_error(truth, offline),
            "memory_after_parity": container_stats(MODEL_API_CONTAINER),
        }
    )
    r.check("parity_max_abs_diff_le_1e-9", cmp["n_above_threshold"] == 0, cmp["max_abs_diff"])


def step_latency(ctx: Context, r: StepResult) -> None:
    import requests

    raw, _ = _evaluation_sample(ctx)
    trips = [trip_request(rec) for rec in raw.to_dict(orient="records")]
    session = requests.Session()
    url = f"{ctx.api_url}{PREDICT_ENDPOINT}"
    for i in range(ctx.warmup_n):
        session.post(url, json={"trips": [trips[i % len(trips)]]}, timeout=30)
    before = histogram_totals(
        session.get(f"{ctx.api_url}/metrics").text, LATENCY_METRIC, PREDICT_ENDPOINT
    )
    seconds: list[float] = []
    errors = 0
    for i in range(ctx.latency_n):
        body = {"trips": [trips[(ctx.warmup_n + i) % len(trips)]]}
        t0 = time.perf_counter()
        resp = session.post(url, json=body, timeout=30)
        seconds.append(time.perf_counter() - t0)
        errors += resp.status_code != 200
    after = histogram_totals(
        session.get(f"{ctx.api_url}/metrics").text, LATENCY_METRIC, PREDICT_ENDPOINT
    )
    count = after[1] - before[1]
    r.data.update(
        {
            "kind": "smoke (sequential, one client, keep-alive); not the PR1 load test",
            "warmup_requests": ctx.warmup_n,
            "client": latency_summary(seconds),
            "server_histogram": {
                "count": count,
                "mean_ms": (after[0] - before[0]) / count * 1000 if count else None,
            },
            "errors": errors,
            "memory_after_latency": container_stats(MODEL_API_CONTAINER),
        }
    )
    r.check("no_errors", errors == 0, errors)
    r.check("server_counted_all", count == ctx.latency_n, count)


def step_reproducibility(ctx: Context, r: StepResult) -> None:
    version = _initial_version(ctx)
    if not r.check("initial_version_known", version is not None):
        return
    out = ctx.out_dir / f"repro-v{version}-host.json"
    out.unlink(missing_ok=True)
    env = {
        **compose_env.mlflow_login_env(ctx.env),
        "MLOPS_MLFLOW_TRACKING_URI": ctx.mlflow_url,
        "MLOPS_STORAGE_KIND": "local",
        "MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD": "false",
        # MLflow writes "🏃 View run ..." to stdout at the end of a run; on Windows a piped
        # stdout uses the ANSI code page and the emoji raises UnicodeEncodeError.
        "MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT": "true",
        "PYTHONIOENCODING": "utf-8",
    }
    base = [
        sys.executable,
        str(REPO / "scripts" / "check_reproducibility.py"),
        "--version",
        version,
    ]
    # First pass: lineage only when it mismatches (exit 2), otherwise it retrains directly.
    t0 = time.monotonic()
    res = run([*base, "--output", str(out)], env=env, timeout=7200)
    expected: dict[str, str] = {}
    if res.returncode == 2:
        first = json_stdout(res)
        reused = bool(ctx.report.step_data("train-initial").get("reused_existing_version"))
        for key in first["lineage_mismatches"]:
            item = first["lineage"][key]
            if key == "data_hashes":
                expected[key] = data_hash_mismatch_kind(item["recorded"], item["current"])
            else:
                expected[key] = code_mismatch_kind(key, reused)
        r.data["first_pass_lineage"] = first["lineage"]
        unexpected = {k: v for k, v in expected.items() if v not in EXPECTED_MISMATCH_KINDS}
        r.data["lineage_mismatches"] = expected
        if not r.check("only_expected_lineage_mismatches", not unexpected, unexpected or None):
            return
        t0 = time.monotonic()
        res = run([*base, "--allow-mismatch", "--output", str(out)], env=env, timeout=7200)
    else:
        r.data["lineage_mismatches"] = expected
    r.data["retrain_wall_s"] = round(time.monotonic() - t0, 1)
    log_path = ctx.out_dir / f"repro-v{version}-host-stderr.txt"
    log_path.write_text(res.stderr[-200_000:], encoding="utf-8")
    r.data["stderr_log"] = rel(log_path)
    ran = res.returncode in (0, 1) and out.is_file()
    if not r.check("check_script_ran", ran, None if ran else res.stderr[-1500:]):
        return
    report = json.loads(out.read_text(encoding="utf-8"))
    r.data["report_file"] = rel(out)
    comparison = report.get("comparison", {})
    r.data.update(
        {
            "booster_sha256": report.get("booster_sha256"),
            "n_metrics": comparison.get("n_metrics"),
            "n_identical": comparison.get("n_identical"),
            "max_abs_rel_diff": comparison.get("max_abs_rel_diff"),
            "main_metrics": {
                k: comparison.get("metrics", {}).get(k)
                for k in ("val_mae", "val_rmse", "variant_b_val_mae", "b0_val_mae")
            },
            "git_dirty": report.get("lineage", {}).get("git_dirty"),
            "retrain_cost": report.get("retrain_cost"),
        }
    )
    r.check("pr10_within_1pct", bool(report.get("pr10_met")), comparison.get("max_abs_rel_diff"))


def _sample_api(ctx: Context, n: int = 5) -> dict[str, Any]:
    """Status of /health, /ready and a few single-trip predictions."""
    import requests

    trip = {
        "pickup_datetime": "2024-01-15T08:30:00",
        "PULocationID": 74,
        "DOLocationID": 236,
        "trip_distance": 2.1,
        "VendorID": 2,
    }
    codes = []
    for _ in range(n):
        try:
            codes.append(
                requests.post(
                    f"{ctx.api_url}{PREDICT_ENDPOINT}", json={"trips": [trip]}, timeout=10
                ).status_code
            )
        except requests.RequestException as exc:
            codes.append(type(exc).__name__)
    return {
        "at": utc_now(),
        "health": http_get(f"{ctx.api_url}/health", 3),
        "ready": http_get(f"{ctx.api_url}/ready", 3),
        "predict_status_codes": codes,
        "restart_count": inspect(MODEL_API_CONTAINER, "{{.RestartCount}}"),
    }


def _mlflow(ctx: Context, action: str) -> dict[str, Any]:
    res = compose(ctx, action, "mlflow", timeout=180)
    out = {"action": action, "at": utc_now(), "rc": res.returncode}
    if action == "start":
        out["health"] = wait_healthy([MLFLOW_CONTAINER], 180)[MLFLOW_CONTAINER]
        out["healthy_at"] = utc_now()
    return out


def _poll_ready(
    ctx: Context, seconds: float, interval: float = 2.0, stop_at: str | None = None
) -> list[dict[str, Any]]:
    """Poll /health and /ready for up to ``seconds``; keep the samples where something changed.

    Stops early when the /ready body reaches ``stop_at`` (e.g. ``"retrying"`` or ``"ready"``).
    """
    trace: list[dict[str, Any]] = []
    end = time.monotonic() + seconds
    last = None
    while time.monotonic() < end:
        h, rd = http_get(f"{ctx.api_url}/health", 3), http_get(f"{ctx.api_url}/ready", 3)
        status = rd[1].get("status") if isinstance(rd[1], dict) else None
        state = (h[0], rd[0], status)
        if state != last:
            trace.append({"at": utc_now(), "health": h[0], "ready": rd[0], "ready_body": rd[1]})
            last = state
        if stop_at is not None and status == stop_at:
            break
        time.sleep(interval)
    return trace


def health_ok_once_up(trace: Sequence[Mapping[str, Any]]) -> bool:
    """True when /health answered 200 in every sample after the process first answered.

    Connection errors before the first answer belong to the container restart itself.
    """
    codes = [t["health"] for t in trace]
    first = next((i for i, c in enumerate(codes) if c is not None), None)
    return first is not None and all(c == 200 for c in codes[first:])


def _seconds_between(start: str, end: str) -> float:
    return round((datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds(), 1)


def first_state_at(trace: Sequence[Mapping[str, Any]], status: str) -> str | None:
    """Time of the first /ready sample whose body has ``status`` (``None`` if never seen)."""
    for sample in trace:
        body = sample.get("ready_body")
        if isinstance(body, dict) and body.get("status") == status:
            return str(sample["at"])
    return None


def ready_attempts(sample: Mapping[str, Any]) -> int | None:
    """``attempts`` of the /ready body in an ``_sample_api`` sample (503 bodies carry it)."""
    body = sample["ready"][1]
    value = body.get("attempts") if isinstance(body, dict) else None
    return value if isinstance(value, int) else None


def ready_status(sample: Mapping[str, Any]) -> str | None:
    """``status`` of the /ready body in an ``_sample_api`` sample."""
    body = sample["ready"][1]
    value = body.get("status") if isinstance(body, dict) else None
    return value if isinstance(value, str) else None


def attempts_grew(first: int | None, second: int | None) -> bool:
    """True when the load attempts rose between two polls (the loader is still retrying)."""
    return first is not None and second is not None and second > first


def step_drills(ctx: Context, r: StepResult) -> None:
    version = _initial_version(ctx)
    if not r.check("initial_version_known", version is not None):
        return
    url = ctx.api_url
    # (a) MLflow stopped while the API serves
    a: dict[str, Any] = {"before": _sample_api(ctx)}
    a["stop_mlflow"] = _mlflow(ctx, "stop")
    time.sleep(5)
    a["during"] = _sample_api(ctx, 20)
    a["start_mlflow"] = _mlflow(ctx, "start")
    a["after"] = _sample_api(ctx)
    r.data["a_mlflow_down_while_serving"] = a
    r.check(
        "a_predictions_and_ready_survive",
        a["during"]["ready"][0] == 200 and set(a["during"]["predict_status_codes"]) == {200},
        {
            "ready": a["during"]["ready"][0],
            "codes": sorted(set(map(str, a["during"]["predict_status_codes"]))),
        },
    )
    # (b) API restarted while MLflow is down: temporary load errors are retried without limit,
    # so after MODEL_LOAD_ATTEMPTS failures /ready says ``retrying`` (never ``failed``). Then
    # bring MLflow back: the API must become ready by itself, without a container restart.
    b: dict[str, Any] = {"stop_mlflow": _mlflow(ctx, "stop")}
    b["restart_api_at"] = utc_now()
    b["restart_rc"] = run(["docker", "restart", MODEL_API_CONTAINER], timeout=120).returncode
    b["trace_mlflow_down"] = _poll_ready(ctx, 300, stop_at="retrying")
    retrying_at = first_state_at(b["trace_mlflow_down"], "retrying")
    b["seconds_restart_to_retrying"] = (
        None if retrying_at is None else _seconds_between(b["restart_api_at"], retrying_at)
    )
    b["state_failed_seen"] = first_state_at(b["trace_mlflow_down"], "failed") is not None
    b["load_attempt_log"] = [
        {k: e.get(k) for k in ("ts", "level", "msg", "attempt")}
        for e in api_log_events(b["restart_api_at"])
        if e.get("level") in {"ERROR", "WARNING"}
    ]
    b["state_before_mlflow_back"] = _sample_api(ctx, 1)
    b["start_mlflow"] = _mlflow(ctx, "start")
    # No restart of the API container from here on. The clock starts when MLflow is started.
    b["trace_mlflow_back"] = _poll_ready(ctx, 180, stop_at="ready")
    ready_at = first_state_at(b["trace_mlflow_back"], "ready")
    b["seconds_mlflow_start_to_ready"] = (
        None if ready_at is None else _seconds_between(b["start_mlflow"]["at"], ready_at)
    )
    b["state_after_mlflow_back"] = _sample_api(ctx, 1)
    recovered = ready_at is not None
    b["recovered_without_restart"] = recovered
    b["restart_count_before_mlflow_back"] = b["state_before_mlflow_back"]["restart_count"]
    b["restart_count_after_mlflow_back"] = b["state_after_mlflow_back"]["restart_count"]
    if not recovered:  # the check below fails; restart only to leave the stack usable
        b["manual_restart_needed"] = True
        b["manual_restart_at"] = utc_now()
        run(["docker", "restart", MODEL_API_CONTAINER], timeout=120)
        after = wait_until(lambda: http_get(f"{url}/ready", 2)[0] == 200, 180, 0.5)
        b["ready_after_manual_restart_s"] = None if after is None else round(after, 1)
    r.data["b_api_restart_while_mlflow_down"] = b
    r.check(
        "b_health_200_while_mlflow_down",
        health_ok_once_up(b["trace_mlflow_down"]),
        [t["health"] for t in b["trace_mlflow_down"]],
    )
    r.check(
        "b_ready_503_retrying_while_mlflow_down",
        b["state_before_mlflow_back"]["ready"][0] == 503
        and retrying_at is not None
        and not b["state_failed_seen"],
        {"seconds_restart_to_retrying": b["seconds_restart_to_retrying"]},
    )
    r.check(
        "b_recovers_without_restart",
        recovered and b["restart_count_before_mlflow_back"] == b["restart_count_after_mlflow_back"],
        {
            "seconds_mlflow_start_to_ready": b["seconds_mlflow_start_to_ready"],
            "restart_count": b["restart_count_after_mlflow_back"],
        },
    )
    # (c) a model version that does not exist: a temporary error, so ``retrying`` and no end
    c: dict[str, Any] = {"bad_version": "999", "started_at": utc_now()}
    res, _ = _start_api(ctx, "999")
    c["up_rc"] = res.returncode
    c["trace"] = _poll_ready(ctx, 240, stop_at="retrying")
    c["first"] = _sample_api(ctx, 1)
    time.sleep(45)  # longer than the largest backoff (30 s) plus one attempt
    c["second"] = _sample_api(ctx, 1)
    events = api_log_events()
    c["log_lines"] = [
        {k: e.get(k) for k in ("ts", "level", "msg", "attempt", "error")}
        for e in events
        if e.get("level") in {"ERROR", "WARNING"}
    ][-8:]
    c["attempts_first"] = ready_attempts(c["first"])
    c["attempts_second"] = ready_attempts(c["second"])
    r.data["c_missing_model_version"] = c
    r.check(
        "c_retrying_503",
        first_state_at(c["trace"], "retrying") is not None
        and c["first"]["ready"][0] == 503
        and c["second"]["ready"][0] == 503
        and ready_status(c["second"]) == "retrying",
        c["second"]["ready"],
    )
    r.check(
        "c_attempts_grow",
        attempts_grew(c["attempts_first"], c["attempts_second"]),
        {"first": c["attempts_first"], "second": c["attempts_second"]},
    )
    r.check("c_no_restarts", c["second"]["restart_count"] == "0", c["second"]["restart_count"])
    r.check(
        "c_logged_retrying_not_final",
        any("still failing, retrying" in str(e.get("msg")) for e in events)
        and not any("MODEL NOT LOADED" in str(e.get("msg")) for e in events),
        c["log_lines"][-1:] if c["log_lines"] else None,
    )


def step_restore(ctx: Context, r: StepResult) -> None:
    version = _initial_version(ctx)
    if not r.check("initial_version_known", version is not None):
        return
    res = compose(ctx, "up", "-d", "--wait", timeout=900)
    r.check("core_up", res.returncode == 0, res.stderr[-800:] if res.returncode else None)
    res, _ = _start_api(ctx, version)
    ready = wait_until(lambda: http_get(f"{ctx.api_url}/ready", 2)[0] == 200, 300, 0.5)
    r.check("model_api_ready", ready is not None, http_get(f"{ctx.api_url}/ready")[1])
    names = [f"{PROJECT}-{s}-1" for s in CORE_SERVICES] + [MODEL_API_CONTAINER]
    health = wait_healthy(names, 240)
    r.data["health"] = health
    r.check("all_healthy", all(v == "healthy" for v in health.values()), health)


STEP_FUNCS: dict[str, Callable[[Context, StepResult], None]] = {
    "stack": step_stack,
    "build-trainer": step_build_trainer,
    "pipeline": step_pipeline,
    "s3-parity": step_s3_parity,
    "train-initial": step_train_initial,
    "bootstrap": step_bootstrap,
    "train-second": step_train_second,
    "build-api": step_build_api,
    "serve": step_serve,
    "parity": step_parity,
    "latency": step_latency,
    "reproducibility": step_reproducibility,
    "drills": step_drills,
    "restore": step_restore,
}


# =========================================================================== main
def git_head() -> tuple[str, bool]:
    commit = run(["git", "rev-parse", "HEAD"], check=True).stdout.strip()
    dirty = bool(run(["git", "status", "--porcelain", "--untracked-files=no"]).stdout.strip())
    return commit, dirty


def run_step(ctx: Context, name: str) -> StepResult:
    """Run one step, never raising: exceptions become a failed check."""
    result = StepResult(name)
    ctx.report.save(result)
    ctx.log(f"[{utc_now()}] step {name} ...")
    t0 = time.monotonic()
    try:
        STEP_FUNCS[name](ctx, result)
    except Exception as exc:  # report and continue with the next step
        result.error = f"{type(exc).__name__}: {exc}"[:3000]
        result.check("no_exception", False, result.error)
    result.duration_s = round(time.monotonic() - t0, 1)
    result.finished_at = utc_now()
    result.status = "passed" if all(c.passed for c in result.checks) else "failed"
    ctx.report.save(result)
    failed = [c.name for c in result.checks if not c.passed]
    ctx.log(f"[{utc_now()}] step {name}: {result.status} ({result.duration_s} s) {failed or ''}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--mirror",
        type=Path,
        default=os.environ.get("TLC_MIRROR"),
        help="TLC mirror directory (trip-data/...); default $TLC_MIRROR",
    )
    parser.add_argument("--steps", help="comma-separated steps to run (default: all)")
    parser.add_argument("--skip", default="", help="comma-separated steps to skip")
    parser.add_argument(
        "--resume", type=Path, help="continue this report; passed steps are skipped"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="result folder; default: the folder of --resume, else reports/e2e",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=REPO / "reports" / "e2e" / "host_reference.json",
        help="host (Windows) training reference for the comparison",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--parity-n", type=int, default=2000)
    parser.add_argument("--latency-n", type=int, default=500)
    parser.add_argument("--warmup-n", type=int, default=50)
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--mlflow-url", default="http://127.0.0.1:5000")
    parser.add_argument("--s3-url", default="http://127.0.0.1:8333")
    return parser


def resolve_out_dir(out_dir: Path | None, resume: Path | None) -> Path:
    """Result folder: as given, else the resumed report's folder, else ``reports/e2e``."""
    if out_dir is not None:
        return out_dir
    if resume is not None:
        return resume.parent
    return REPO / "reports" / "e2e"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.out_dir = resolve_out_dir(args.out_dir, args.resume)
    commit, dirty = git_head()
    env_values = parse_env_file(
        (ENV_FILE if ENV_FILE.exists() else ENV_TEMPLATE).read_text(encoding="utf-8")
    )
    version_tag = env_values.get("MLOPS_VERSION", "0.2.0")
    compose_overrides = {
        "MLOPS_GIT_COMMIT": commit,
        "MLOPS_VERSION": version_tag,
        "MLOPS_BUILD_DATE": utc_now(),
    }
    if args.resume:
        report = Report.load(args.resume)
    else:
        report = Report.new(
            args.out_dir,
            {
                "started_at": utc_now(),
                "git": {"commit": commit, "dirty": dirty},
                "host": {"os": platform.platform(), "python": platform.python_version()},
                "note": "timings were taken on a shared machine while other jobs were running",
                "settings": {
                    "months": list(PIPELINE_MONTHS),
                    "initial_batch": INITIAL_BATCH,
                    "second_batch": SECOND_BATCH,
                    "seed": args.seed,
                    "parity_n": args.parity_n,
                    "latency_n": args.latency_n,
                    "warmup_n": args.warmup_n,
                },
            },
        )
    ctx = Context(
        mirror=Path(args.mirror) if args.mirror else None,
        out_dir=args.out_dir,
        reference_path=args.reference,
        git_commit=commit,
        version_tag=version_tag,
        seed=args.seed,
        parity_n=args.parity_n,
        latency_n=args.latency_n,
        warmup_n=args.warmup_n,
        api_url=args.api_url.rstrip("/"),
        mlflow_url=args.mlflow_url.rstrip("/"),
        s3_url=args.s3_url.rstrip("/"),
        env=env_values,
        report=report,
        compose_env=compose_overrides,
    )
    # The host-side MLflow client of this process logs in as the service user (an existing
    # MLFLOW_TRACKING_USERNAME / _PASSWORD wins).
    for key, value in compose_env.mlflow_login_env(env_values).items():
        os.environ.setdefault(key, value)
    requested = [s for s in (args.steps or "").split(",") if s] or None
    skipped = [s for s in args.skip.split(",") if s]
    # With --resume, passed steps are skipped unless they are named in --steps.
    done = report.passed_steps() if args.resume and requested is None else []
    steps = select_steps(requested, skipped, done)
    report.save()
    print(f"report: {report.path}")
    for name in steps:
        run_step(ctx, name)
    print(f"overall: {report.content['overall']}  report: {report.path}")
    return 0 if report.content["overall"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
