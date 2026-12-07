"""Smoke test and resilience checks of the kind cluster "mlops".

The model API is deployed by Argo CD (Application ``argocd/model-api``) from Git. Sub-commands
(all talk to the cluster through the published loopback ports and
``kubectl --context kind-mlops``; each writes one JSON file with ``--out``):

``smoke``      MLflow health, S3 buckets, the served version in the registry, the Argo CD
               Application (``Synced``, ``Healthy``, synced revision = head of the tracked
               revision on GitHub), every API pod runs ``<image.repository>@<image.digest>`` of
               the values file at that revision, ``/health``, ``/ready``, ``/version`` and one
               prediction serve ``model.version`` of that file (and ``--expect-version``), time
               from pod creation to ready, Pod Security admission of ``serving`` and ``argocd``.
``self-heal``  with ``--replicas N``: delete one API pod while a client sends one request
               every 100 ms; seconds until the Deployment is fully ready again, failed requests.
``rollout``    with 2 replicas: a harmless change (log level) and back, the same client
               running throughout.
``gitops-drift``  scale the Deployment by hand (``kubectl scale``) and measure the seconds until
               Argo CD has restored the state in Git; the same client running throughout.
``control-plane``  etcd "took too long" warnings and kube-system restarts (health of the node).
``footprint``  memory and CPU of the node container (``docker stats``) and of every pod
               container (``crictl stats`` inside the node) for ``--duration`` seconds.

With ``selfHeal: true`` Argo CD reverts any change made to the release outside Git, so
``self-heal`` and ``rollout`` set a TEMPORARY Helm parameter override on the Application
(``spec.source.helm.parameters``), wait until Argo CD has applied it, measure, and remove it
again at the end (also when the drill fails); the report records both. ``self-heal``,
``rollout`` and ``gitops-drift`` also sample the footprint while they run. The client opens a
new connection for every request, so each one is routed by the Service afresh.

Usage (repository root)::

    uv run python scripts/cluster_smoke.py smoke --expect-version 1 --out reports/cluster/smoke.json
    uv run python scripts/cluster_smoke.py self-heal --replicas 2 --out reports/cluster/heal.json
    uv run python scripts/cluster_smoke.py gitops-drift --out reports/cluster/drift.json
"""

from __future__ import annotations

import argparse
import json
import os
import posixpath
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = REPO_ROOT / "deploy" / ".env"
CONTEXT = "kind-mlops"
NODE_CONTAINER = "mlops-control-plane"
SERVING_NS = "serving"
ARGOCD_NS = "argocd"
APP_NAME = "model-api"  # Argo CD Application = Helm release = Deployment name
RELEASE = "model-api"
API_SELECTOR = "app.kubernetes.io/name=model-api"
MLFLOW_URI = "http://127.0.0.1:15000"
S3_URI = "http://127.0.0.1:18333"
API_URI = "http://127.0.0.1:18000"
ARGOCD_URI = "http://127.0.0.1:18080"
MODEL_NAME = "nyc-green-duration"
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
DRIFT_LIMIT_S = 180.0  # gitops-drift fails if Argo CD has not restored Git's state by then
BUCKETS = (
    "raw",
    "validated",
    "quarantine",
    "features",
    "reference",
    "mlflow-artifacts",
    "dvc-store",
)
SAMPLE_TRIP = {
    "pickup_datetime": "2023-12-14T08:30:00",
    "PULocationID": 74,
    "DOLocationID": 236,
    "trip_distance": 2.1,
    "VendorID": 2,
}
_SIZE_RE = re.compile(r"^\s*([0-9.]+)\s*([KMGT]?i?B)\s*$")
_UNITS = {"B": 1, "KB": 1e3, "MB": 1e6, "GB": 1e9, "TB": 1e12, "KiB": 1024, "MiB": 1024**2}
_UNITS |= {"GiB": 1024**3, "TiB": 1024**4}


# --------------------------------------------------------------------------- pure helpers
@dataclass(frozen=True)
class Probe:
    """One client request: when it was sent (s since start), outcome and served version."""

    t: float
    ok: bool
    status: int | None
    latency_ms: float
    model_version: str | None = None
    error: str | None = None


def summarise_probes(probes: Sequence[Probe], gap_s: float = 0.5) -> dict[str, Any]:
    """Counts, latency percentiles and the windows of consecutive failures."""
    failed = [p for p in probes if not p.ok]
    windows: list[dict[str, Any]] = []
    for p in failed:
        if windows and p.t - windows[-1]["end_s"] <= gap_s:
            windows[-1]["end_s"] = round(p.t, 3)
            windows[-1]["count"] += 1
        else:
            windows.append({"start_s": round(p.t, 3), "end_s": round(p.t, 3), "count": 1})
    latencies = sorted(p.latency_ms for p in probes if p.ok)
    errors: dict[str, int] = {}
    for p in failed:
        key = str(p.status) if p.status is not None else (p.error or "error").split(":")[0]
        errors[key] = errors.get(key, 0) + 1
    return {
        "sent": len(probes),
        "ok": len(probes) - len(failed),
        "failed": len(failed),
        "failure_windows": windows,
        "errors": errors,
        "versions_served": sorted({p.model_version for p in probes if p.model_version}),
        "latency_ms": percentiles(latencies),
    }


def percentiles(values: Sequence[float]) -> dict[str, float | None]:
    """p50 / p95 / max of sorted ``values`` (None when empty)."""
    if not values:
        return {"p50": None, "p95": None, "max": None}
    ordered = sorted(values)

    def at(q: float) -> float:
        return round(ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1) + 0.5))], 2)

    return {"p50": at(0.5), "p95": at(0.95), "max": round(ordered[-1], 2)}


def parse_size(text: str) -> float:
    """``"1.5GiB"`` -> bytes (docker stats notation)."""
    match = _SIZE_RE.match(text)
    if not match:
        raise ValueError(f"cannot parse size {text!r}")
    return float(match.group(1)) * _UNITS[match.group(2)]


def parse_docker_stats(line: str) -> dict[str, float]:
    """Memory (MiB) and CPU (% of one core) from one ``docker stats --format '{{json .}}'``."""
    data = json.loads(line)
    used = data["MemUsage"].split("/")[0]
    return {
        "mem_mib": round(parse_size(used) / 1024**2, 1),
        "cpu_pct": float(data["CPUPerc"].rstrip("%")),
    }


def parse_crictl_stats(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """``container id -> pod, container, memory working set (MiB), CPU nanoseconds``."""
    out: dict[str, dict[str, Any]] = {}
    for item in payload.get("stats", []):
        attrs = item.get("attributes", {})
        labels = attrs.get("labels", {})
        mem = ((item.get("memory") or {}).get("workingSetBytes") or {}).get("value")
        cpu = ((item.get("cpu") or {}).get("usageCoreNanoSeconds") or {}).get("value")
        out[attrs.get("id", "")] = {
            "namespace": labels.get("io.kubernetes.pod.namespace"),
            "pod": labels.get("io.kubernetes.pod.name"),
            "container": labels.get("io.kubernetes.container.name"),
            "mem_mib": round(int(mem) / 1024**2, 1) if mem is not None else None,
            "cpu_ns": int(cpu) if cpu is not None else None,
        }
    return out


def cpu_rates(
    first: dict[str, dict[str, Any]], second: dict[str, dict[str, Any]], seconds: float
) -> dict[str, float]:
    """CPU in % of one core per container id between two crictl samples."""
    rates = {}
    for cid, now in second.items():
        before = first.get(cid)
        if before and now["cpu_ns"] is not None and before["cpu_ns"] is not None and seconds > 0:
            rates[cid] = round(100 * (now["cpu_ns"] - before["cpu_ns"]) / (seconds * 1e9), 2)
    return rates


def pod_ready_seconds(pod: dict[str, Any]) -> float | None:
    """Seconds from a pod's creation to its Ready condition (1 s resolution of the API)."""
    created = pod["metadata"].get("creationTimestamp")
    for cond in pod.get("status", {}).get("conditions", []):
        if cond.get("type") == "Ready" and cond.get("status") == "True" and created:
            return (parse_ts(cond["lastTransitionTime"]) - parse_ts(created)).total_seconds()
    return None


def parse_ts(value: str) -> datetime:
    """Kubernetes RFC 3339 timestamp."""
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def summarise_series(values: Sequence[float]) -> dict[str, float | None]:
    """Mean and peak of a sample series."""
    if not values:
        return {"mean": None, "peak": None, "samples": 0}
    return {
        "mean": round(statistics.fmean(values), 2),
        "peak": round(max(values), 2),
        "samples": len(values),
    }


# --------------------------------------------------------------------------- GitOps helpers (pure)
def parse_ls_remote(output: str, revision: str) -> str | None:
    """Commit SHA of ``revision`` (branch, tag or SHA) in ``git ls-remote`` output, or None.

    A branch wins over a tag of the same name; an annotated tag resolves to its commit (``^{}``).
    """
    if SHA_RE.fullmatch(revision):
        return revision
    refs: dict[str, str] = {}
    for line in output.splitlines():
        parts = line.split()
        if len(parts) == 2:
            refs[parts[1]] = parts[0]
    for ref in (
        f"refs/heads/{revision}",
        f"refs/tags/{revision}^{{}}",
        f"refs/tags/{revision}",
        revision,
    ):
        if ref in refs:
            return refs[ref]
    return None


def github_raw_url(repo_url: str, sha: str, path: str) -> str:
    """URL of one file of a public GitHub repository at a commit (raw.githubusercontent.com)."""
    match = re.fullmatch(r"https://github\.com/([^/]+)/([^/]+?)(?:\.git)?/?", repo_url)
    if not match:
        raise ValueError(f"not a GitHub HTTPS repository URL: {repo_url}")
    if not SHA_RE.fullmatch(sha):
        raise ValueError(f"not a full commit SHA: {sha}")
    return f"https://raw.githubusercontent.com/{match[1]}/{match[2]}/{sha}/{path.lstrip('/')}"


def values_file_path(source: dict[str, Any]) -> str:
    """Repository path of the (single) Helm values file of an Application source."""
    files = (source.get("helm") or {}).get("valueFiles") or []
    if len(files) != 1:
        raise ValueError(f"expected exactly one helm.valueFiles entry, got {files}")
    return posixpath.normpath(posixpath.join(source["path"], files[0]))


def helm_parameters(app: dict[str, Any]) -> dict[str, str]:
    """``name -> value`` of the Helm parameter overrides on an Application object."""
    params = ((app.get("spec") or {}).get("source") or {}).get("helm", {}).get("parameters") or []
    return {p["name"]: str(p["value"]) for p in params}


def parameter_list(values: dict[str, Any]) -> list[dict[str, str]]:
    """Helm parameter list (``spec.source.helm.parameters``) from ``name -> value``."""
    return [{"name": k, "value": str(v)} for k, v in values.items()]


def effective_model_version(
    values: dict[str, Any], parameters: dict[str, str]
) -> tuple[int | None, str]:
    """The ``model.version`` Argo CD renders, and where it comes from.

    A Helm parameter override on the Application wins over the values file (Helm ``--set``).
    """
    if "model.version" in parameters:
        raw: Any = parameters["model.version"]
        source = "application helm parameter override"
    else:
        raw = (values.get("model") or {}).get("version")
        source = "values file"
    if raw is None:
        return None, source
    if isinstance(raw, bool) or not re.fullmatch(r"[1-9][0-9]*", str(raw)):
        raise ValueError(f"model.version must be a version number, got {raw!r} ({source})")
    if source == "values file" and not isinstance(raw, int):
        raise ValueError(f"model.version in the values file must be an integer, got {raw!r}")
    return int(raw), source


def expected_image(values: dict[str, Any]) -> str:
    """``<image.repository>@<image.digest>`` of a values file (the pod's image reference)."""
    image = values.get("image") or {}
    repo, digest = image.get("repository"), image.get("digest")
    if not repo or not digest or not DIGEST_RE.fullmatch(str(digest)):
        raise ValueError(f"values file has no image.repository/image.digest pair: {image}")
    return f"{repo}@{digest}"


def app_summary(app: dict[str, Any]) -> dict[str, Any]:
    """Sync, health, revisions and the last operation of an Argo CD Application object."""
    status = app.get("status") or {}
    sync = status.get("sync") or {}
    op = status.get("operationState") or {}
    source = (app.get("spec") or {}).get("source") or {}
    return {
        "sync_status": sync.get("status"),
        "health_status": (status.get("health") or {}).get("status"),
        "synced_revision": sync.get("revision"),
        "target_revision": source.get("targetRevision"),
        "repo_url": source.get("repoURL"),
        "helm_parameters": helm_parameters(app),
        # the parameters of the source the sync status was last computed for
        "compared_parameters": {
            p["name"]: str(p["value"])
            for p in (((sync.get("comparedTo") or {}).get("source") or {}).get("helm") or {}).get(
                "parameters"
            )
            or []
        },
        "operation_phase": op.get("phase"),
        "operation_started": op.get("startedAt"),
        "operation_message": (op.get("message") or "")[:300],
        "conditions": [
            f"{c.get('type')}: {c.get('message', '')[:200]}" for c in status.get("conditions", [])
        ],
    }


def synced_and_healthy(summary: dict[str, Any], revision: str | None = None) -> bool:
    """Application is Synced and Healthy (at ``revision`` when given)."""
    ok = summary["sync_status"] == "Synced" and summary["health_status"] == "Healthy"
    return ok and (revision is None or summary["synced_revision"] == revision)


def deployment_settled(dep: dict[str, Any]) -> bool:
    """The Deployment's latest spec is rolled out and every desired replica is ready."""
    spec, status = dep.get("spec") or {}, dep.get("status") or {}
    want = spec.get("replicas", 1)
    return (
        status.get("observedGeneration", 0) >= dep["metadata"].get("generation", 0)
        and status.get("updatedReplicas", 0) == want
        and status.get("readyReplicas", 0) == want
        and status.get("replicas", 0) == want
    )


def container_env(dep: dict[str, Any], name: str) -> str | None:
    """Value of one env variable of the first container of a Deployment."""
    (c, *_) = dep["spec"]["template"]["spec"]["containers"]
    for e in c.get("env", []):
        if e["name"] == name:
            return e.get("value")
    return None


# --------------------------------------------------------------------------- process helpers
def log(message: str) -> None:
    """Progress line on stderr."""
    print(f"[{datetime.now(UTC).strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


def find_tool(name: str) -> str:
    """PATH first, then ``~/.local/bin`` (kind and helm live there on this machine)."""
    found = shutil.which(name)
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / f"{name}.exe"
    if candidate.is_file():
        return str(candidate)
    raise RuntimeError(f"{name} not found on PATH or in ~/.local/bin")


def sh(
    cmd: Sequence[str], *, check: bool = True, timeout: float = 900
) -> subprocess.CompletedProcess[str]:
    """Run a command without a shell and capture text output."""
    proc = subprocess.run(
        list(cmd),
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        timeout=timeout,
        check=False,
        cwd=REPO_ROOT,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"{Path(cmd[0]).name} {' '.join(cmd[1:4])} exited {proc.returncode}: "
            f"{proc.stderr.strip()[-1500:]}"
        )
    return proc


def kubectl(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    """kubectl pinned to the kind context."""
    return sh([find_tool("kubectl"), "--context", CONTEXT, *args], check=check)


def get_application() -> dict[str, Any]:
    """The Argo CD Application object of the model API."""
    return json.loads(kubectl("-n", ARGOCD_NS, "get", "application", APP_NAME, "-o", "json").stdout)


def get_deployment() -> dict[str, Any]:
    """The model API Deployment object."""
    return json.loads(kubectl("-n", SERVING_NS, "get", "deployment", RELEASE, "-o", "json").stdout)


def remote_head(repo_url: str, revision: str) -> str:
    """Commit SHA of ``revision`` in the remote repository (``git ls-remote``)."""
    if SHA_RE.fullmatch(revision):
        return revision
    out = sh([find_tool("git"), "ls-remote", repo_url, revision], timeout=60).stdout
    sha = parse_ls_remote(out, revision)
    if sha is None:
        raise RuntimeError(f"revision {revision!r} not found in {repo_url}")
    return sha


def fetch_values(repo_url: str, sha: str, path: str) -> dict[str, Any]:
    """The values file as committed at ``sha`` in the public repository."""
    import yaml

    url = github_raw_url(repo_url, sha, path)
    with urllib.request.urlopen(url, timeout=30) as resp:
        return yaml.safe_load(resp.read().decode("utf-8")) or {}


def desired_state(app: dict[str, Any] | None = None) -> dict[str, Any]:
    """What Git (plus any parameter override on the Application) asks Argo CD to run."""
    app = app or get_application()
    source = app["spec"]["source"]
    sha = remote_head(source["repoURL"], source["targetRevision"])
    path = values_file_path(source)
    values = fetch_values(source["repoURL"], sha, path)
    params = helm_parameters(app)
    version, version_source = effective_model_version(values, params)
    if "replicaCount" in params:
        replicas = params["replicaCount"]
    elif "replicaCount" in values:
        replicas = values["replicaCount"]
    else:  # the chart's own default at the same commit
        chart = fetch_values(source["repoURL"], sha, posixpath.join(source["path"], "values.yaml"))
        replicas = chart.get("replicaCount", 1)
    return {
        "repo_url": source["repoURL"],
        "target_revision": source["targetRevision"],
        "head_sha": sha,
        "values_file": path,
        "image": expected_image(values),
        "model_version": version,
        "model_version_source": version_source,
        "helm_parameters": params,
        "replicas": int(replicas),
    }


def api_pods(*, include_terminating: bool = False) -> list[dict[str, Any]]:
    """The model API pods (JSON objects); terminating pods only on request."""
    out = kubectl("-n", SERVING_NS, "get", "pods", "-l", API_SELECTOR, "-o", "json").stdout
    items = json.loads(out)["items"]
    if include_terminating:
        return items
    return [p for p in items if not p["metadata"].get("deletionTimestamp")]


def is_ready(pod: dict[str, Any]) -> bool:
    """Ready condition true and not being deleted."""
    if pod["metadata"].get("deletionTimestamp"):
        return False
    return any(
        c.get("type") == "Ready" and c.get("status") == "True"
        for c in pod.get("status", {}).get("conditions", [])
    )


def read_env(path: Path) -> dict[str, str]:
    """``KEY=VALUE`` lines of a dotenv file."""
    values: dict[str, str] = {}
    if path.is_file():
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                values[key.strip()] = value.strip()
    return values


# --------------------------------------------------------------------------- client + sampler
class Client(threading.Thread):
    """Sends one prediction request every ``interval`` seconds until stopped."""

    def __init__(self, interval: float = 0.1, timeout: float = 2.0) -> None:
        super().__init__(daemon=True, name="probe-client")
        self.interval = interval
        self.timeout = timeout
        self.probes: list[Probe] = []
        self._stop_event = threading.Event()
        self.t0 = time.perf_counter()

    def now(self) -> float:
        """Seconds since the client started."""
        return time.perf_counter() - self.t0

    def run(self) -> None:
        import requests

        n = 0
        while not self._stop_event.is_set():
            target = n * self.interval
            delay = target - self.now()
            if delay > 0:
                self._stop_event.wait(delay)
            sent = self.now()
            try:
                resp = requests.post(
                    f"{API_URI}/v1/predict", json={"trips": [SAMPLE_TRIP]}, timeout=self.timeout
                )
                latency = (self.now() - sent) * 1000
                version = None
                if resp.status_code == 200:
                    version = str(resp.json()["model"]["version"])
                self.probes.append(
                    Probe(
                        round(sent, 3),
                        resp.status_code == 200,
                        resp.status_code,
                        round(latency, 2),
                        version,
                    )
                )
            except Exception as exc:  # connection refused / reset / timeout all count as failures
                latency = (self.now() - sent) * 1000
                self.probes.append(
                    Probe(
                        round(sent, 3),
                        False,
                        None,
                        round(latency, 2),
                        None,
                        f"{type(exc).__name__}: {exc}"[:200],
                    )
                )
            n += 1

    def stop(self) -> list[Probe]:
        """Stop and return all probes."""
        self._stop_event.set()
        self.join(10)
        return self.probes


class Sampler(threading.Thread):
    """Samples ``docker stats`` of the node and ``crictl stats`` of every container."""

    def __init__(self, interval: float = 5.0) -> None:
        super().__init__(daemon=True, name="footprint")
        self.interval = interval
        self.node: list[dict[str, float]] = []
        self.containers: dict[str, dict[str, Any]] = {}
        self.cpu: dict[str, list[float]] = {}
        self.mem: dict[str, list[float]] = {}
        self.errors: list[str] = []
        self._stop_event = threading.Event()

    def _crictl(self) -> tuple[float, dict[str, dict[str, Any]]]:
        out = sh(
            ["docker", "exec", NODE_CONTAINER, "crictl", "stats", "-o", "json"], timeout=60
        ).stdout
        return time.perf_counter(), parse_crictl_stats(json.loads(out))

    def run(self) -> None:
        previous: tuple[float, dict[str, dict[str, Any]]] | None = None
        while not self._stop_event.is_set():
            try:
                line = sh(
                    ["docker", "stats", "--no-stream", "--format", "{{json .}}", NODE_CONTAINER],
                    timeout=60,
                ).stdout.strip()
                self.node.append(parse_docker_stats(line))
                current = self._crictl()
                for cid, info in current[1].items():
                    self.containers[cid] = info
                    if info["mem_mib"] is not None:
                        self.mem.setdefault(cid, []).append(info["mem_mib"])
                if previous is not None:
                    for cid, rate in cpu_rates(
                        previous[1], current[1], current[0] - previous[0]
                    ).items():
                        self.cpu.setdefault(cid, []).append(rate)
                previous = current
            except Exception as exc:
                self.errors.append(str(exc)[:200])
            self._stop_event.wait(self.interval)

    def stop(self) -> dict[str, Any]:
        """Stop and summarise per node and per pod container."""
        self._stop_event.set()
        self.join(30)
        per_container = []
        for cid, info in sorted(
            self.containers.items(), key=lambda kv: (kv[1]["namespace"] or "", kv[1]["pod"] or "")
        ):
            per_container.append(
                {
                    "namespace": info["namespace"],
                    "pod": info["pod"],
                    "container": info["container"],
                    "mem_mib": summarise_series(self.mem.get(cid, [])),
                    "cpu_pct": summarise_series(self.cpu.get(cid, [])),
                }
            )
        return {
            "interval_s": self.interval,
            "node": {
                "mem_mib": summarise_series([s["mem_mib"] for s in self.node]),
                "cpu_pct": summarise_series([s["cpu_pct"] for s in self.node]),
            },
            "containers": per_container,
            "errors": self.errors[:5],
            "units": "memory MiB (node: docker stats; containers: working set); CPU % of one core",
        }


# --------------------------------------------------------------------------- smoke
def check(name: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Run one smoke check and record pass/fail with timing."""
    started = time.perf_counter()
    try:
        detail = fn()
        result = {"name": name, "ok": True, **detail}
    except Exception as exc:
        result = {"name": name, "ok": False, "error": f"{type(exc).__name__}: {exc}"[:500]}
    result["seconds"] = round(time.perf_counter() - started, 3)
    log(f"{'PASS' if result['ok'] else 'FAIL'} {name}")
    return result


def smoke(expect_version: int | None) -> dict[str, Any]:
    """All smoke checks; ``ok`` only if every one passed."""
    import requests

    state: dict[str, Any] = {}

    def desired(app: dict[str, Any] | None = None) -> dict[str, Any]:
        if "desired" not in state:
            state["desired"] = desired_state(app)
        return state["desired"]

    def expected() -> str:
        version = desired()["model_version"]
        if version is None:
            raise AssertionError("the values file sets no model.version")
        if expect_version is not None and version != expect_version:
            raise AssertionError(f"Git asks for version {version}, expected {expect_version}")
        return str(version)

    def mlflow_health() -> dict[str, Any]:
        health = requests.get(f"{MLFLOW_URI}/health", timeout=10)
        health.raise_for_status()
        version = requests.get(f"{MLFLOW_URI}/version", timeout=10)
        version.raise_for_status()
        return {"health": health.text.strip(), "server_version": version.text.strip()}

    def s3_buckets() -> dict[str, Any]:
        import boto3
        from botocore.config import Config

        env = read_env(ENV_FILE)
        s3 = boto3.client(
            "s3",
            endpoint_url=S3_URI,
            aws_access_key_id=env["S3_ACCESS_KEY_ID"],
            aws_secret_access_key=env["S3_SECRET_ACCESS_KEY"],
            region_name=env.get("S3_REGION", "us-east-1"),
            config=Config(s3={"addressing_style": "path"}, retries={"max_attempts": 2}),
        )
        names = sorted(b["Name"] for b in s3.list_buckets()["Buckets"])
        missing = sorted(set(BUCKETS) - set(names))
        if missing:
            raise AssertionError(f"missing buckets {missing}")
        objects = s3.list_objects_v2(Bucket="mlflow-artifacts", MaxKeys=1000).get("KeyCount", 0)
        return {"buckets": names, "mlflow_artifact_objects_listed": objects}

    def argocd_application() -> dict[str, Any]:
        app = get_application()
        summary = app_summary(app)
        if not synced_and_healthy(summary):
            raise AssertionError(
                f"Application is {summary['sync_status']}/{summary['health_status']}: "
                f"{summary['conditions'] or summary['operation_message']}"
            )
        want = desired(app)
        if summary["synced_revision"] != want["head_sha"]:
            raise AssertionError(
                f"synced revision {summary['synced_revision']} is not the head "
                f"{want['head_sha']} of {want['target_revision']} on GitHub"
            )
        ui = requests.get(f"{ARGOCD_URI}/healthz", timeout=10)
        ui.raise_for_status()
        return {"application": summary, "desired": want, "ui_healthz": ui.text.strip()}

    def registry() -> dict[str, Any]:
        os.environ.setdefault("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", "false")
        from mlflow import MlflowClient
        from mlflow.exceptions import MlflowException

        version = expected()
        client = MlflowClient(tracking_uri=MLFLOW_URI, registry_uri=MLFLOW_URI)
        mv = client.get_model_version(MODEL_NAME, version)  # raises if it does not exist
        try:
            champion = str(client.get_model_version_by_alias(MODEL_NAME, "champion").version)
        except MlflowException as exc:
            if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
                raise
            champion = None
        return {
            "served_version": version,
            "run_id": mv.run_id,
            "champion_version": champion,
            "served_is_champion": champion == version,
        }

    def api_health() -> dict[str, Any]:
        resp = requests.get(f"{API_URI}/health", timeout=5)
        resp.raise_for_status()
        ready = requests.get(f"{API_URI}/ready", timeout=5)
        ready.raise_for_status()
        return {"health": resp.json(), "ready": ready.json()}

    def api_version() -> dict[str, Any]:
        want = expected()
        body = requests.get(f"{API_URI}/version", timeout=5).json()
        model = body.get("model", {})
        if str(model.get("version")) != want or model.get("name") != MODEL_NAME:
            raise AssertionError(
                f"/version serves {model.get('name')} v{model.get('version')}, Git asks for "
                f"v{want} ({desired()['model_version_source']})"
            )
        return {"version": body, "model_version_source": desired()["model_version_source"]}

    def api_predict() -> dict[str, Any]:
        want = expected()
        started = time.perf_counter()
        resp = requests.post(f"{API_URI}/v1/predict", json={"trips": [SAMPLE_TRIP]}, timeout=10)
        latency = round((time.perf_counter() - started) * 1000, 2)
        resp.raise_for_status()
        body = resp.json()
        served = body["model"]["version"]
        if str(served) != want:
            raise AssertionError(f"prediction served by version {served}, expected {want}")
        return {"request": SAMPLE_TRIP, "response": body, "latency_ms": latency}

    def pods() -> dict[str, Any]:
        items = api_pods()
        if not items or not all(is_ready(p) for p in items):
            raise AssertionError("not every model API pod is ready")
        image = desired()["image"]
        wrong = [
            (p["metadata"]["name"], c["image"])
            for p in items
            for c in p["spec"]["containers"]
            if c["image"] != image
        ]
        if wrong:
            raise AssertionError(f"pods do not run {image} (values file at the revision): {wrong}")
        return {
            "expected_image": image,
            "pods": [
                {
                    "name": p["metadata"]["name"],
                    "created": p["metadata"]["creationTimestamp"],
                    "creation_to_ready_s": pod_ready_seconds(p),
                    "restarts": sum(
                        c.get("restartCount", 0) for c in p["status"].get("containerStatuses", [])
                    ),
                    "image": p["spec"]["containers"][0]["image"],
                    "image_id": (p["status"].get("containerStatuses") or [{}])[0].get("imageID"),
                    "model_version_label": p["metadata"]["labels"].get(
                        "mlops-framework/model-version"
                    ),
                }
                for p in items
            ],
        }

    def pod_security(namespace: str) -> Callable[[], dict[str, Any]]:
        def run_check() -> dict[str, Any]:
            labels = json.loads(kubectl("get", "ns", namespace, "-o", "json").stdout)["metadata"][
                "labels"
            ]
            enforce = labels.get("pod-security.kubernetes.io/enforce")
            if enforce != "restricted":
                raise AssertionError(f"{namespace} namespace enforce label is {enforce}")
            relabel = kubectl(
                "label",
                "--dry-run=server",
                "--overwrite",
                "ns",
                namespace,
                "pod-security.kubernetes.io/enforce=restricted",
            )
            violations = [
                ln for ln in relabel.stderr.splitlines() if "violate" in ln or "Warning" in ln
            ]
            if violations:
                raise AssertionError(f"running pods violate 'restricted': {violations}")
            bad = kubectl(
                "-n",
                namespace,
                "run",
                "pss-probe",
                "--image=busybox:1.37",
                "--restart=Never",
                "--dry-run=server",
                "--privileged",
                "--",
                "true",
                check=False,
            )
            rejected = bad.returncode != 0 and "forbidden" in bad.stderr.lower()
            if not rejected:
                raise AssertionError(
                    f"a privileged pod was not rejected: {bad.stdout} {bad.stderr}"
                )
            return {
                "namespace": namespace,
                "enforce": enforce,
                "running_pods_admitted": True,
                "relabel_dry_run_warnings": violations,
                "privileged_pod_rejected": rejected,
                "rejection_message": bad.stderr.strip()[:400],
            }

        return run_check

    checks = [
        check("mlflow_health", mlflow_health),
        check("s3_buckets", s3_buckets),
        check("argocd_application", argocd_application),
        check("registry_version", registry),
        check("api_health_ready", api_health),
        check("api_version", api_version),
        check("api_predict", api_predict),
        check("api_pods", pods),
        check("pod_security", pod_security(SERVING_NS)),
        check("pod_security_argocd", pod_security(ARGOCD_NS)),
    ]
    desired_info = state.get("desired")
    return {
        "ok": all(c["ok"] for c in checks),
        "expect_version": expect_version,
        "desired": desired_info,
        "checks": checks,
    }


# --------------------------------------------------------------------------- resilience
def wait_until(predicate: Callable[[], bool], timeout: float, poll: float = 0.5) -> float:
    """Seconds until ``predicate`` is true; raise TimeoutError otherwise."""
    started = time.perf_counter()
    while time.perf_counter() - started < timeout:
        if predicate():
            return time.perf_counter() - started
        time.sleep(poll)
    raise TimeoutError(f"condition not met within {timeout} s")


class ParameterOverride:
    """A TEMPORARY Helm parameter override on the Argo CD Application, for the drills only.

    With ``selfHeal: true`` a change made with ``helm upgrade`` or ``kubectl`` is reverted, so
    the drills change the release through ``spec.source.helm.parameters`` of the Application
    and remove the override again with :meth:`restore` (call it in ``finally``). Overrides that
    were already on the Application (e.g. a test-only ``model.version``) are kept throughout.
    """

    def __init__(self, timeout: float = 900.0) -> None:
        self.timeout = timeout
        app = get_application()
        self.original = helm_parameters(app)
        self.original_list = (app["spec"]["source"].get("helm") or {}).get("parameters")
        self.events: list[dict[str, Any]] = []
        self.removed = False

    def apply(self, values: dict[str, Any], check: Callable[[dict[str, Any]], bool]) -> float:
        """Set the original parameters plus ``values``; seconds until Argo CD has rolled it out."""
        merged = {**self.original, **{k: str(v) for k, v in values.items()}}
        seconds = self._patch(parameter_list(merged), check)
        self.events.append({"set": {k: str(v) for k, v in values.items()}, "seconds": seconds})
        return seconds

    def restore(self) -> float:
        """Put the Application's parameters back as they were; wait for Synced and Healthy."""
        seconds = self._patch(self.original_list or None, None)
        self.removed = True
        self.events.append({"restored": self.original, "seconds": seconds})
        return seconds

    def report(self) -> dict[str, Any]:
        """What was overridden and that it was removed."""
        return {
            "mechanism": "temporary Helm parameter override on the Argo CD Application "
            "(spec.source.helm.parameters, kubectl patch), removed at the end",
            "parameters_before": self.original,
            "events": self.events,
            "removed": self.removed,
        }

    def _patch(
        self,
        params: list[dict[str, str]] | None,
        check: Callable[[dict[str, Any]], bool] | None,
    ) -> float:
        wanted = {p["name"]: str(p["value"]) for p in params or []}
        started = time.perf_counter()
        patch = {"spec": {"source": {"helm": {"parameters": params}}}}
        kubectl(
            "-n",
            ARGOCD_NS,
            "patch",
            "application",
            APP_NAME,
            "--type",
            "merge",
            "-p",
            json.dumps(patch),
        )

        def done() -> bool:
            summary = app_summary(get_application())
            # Synced must refer to the new parameters (a change that renders the same
            # manifests needs no sync operation, so the operation is not waited for).
            if summary["compared_parameters"] != wanted:
                return False
            if not synced_and_healthy(summary):
                return False
            dep = get_deployment()
            return deployment_settled(dep) and (check is None or check(dep))

        try:
            wait_until(done, self.timeout, poll=1.0)
        except TimeoutError as exc:
            summary = app_summary(get_application())
            raise TimeoutError(
                f"Argo CD did not apply the parameters {params} within {self.timeout} s: {summary}"
            ) from exc
        return round(time.perf_counter() - started, 2)


def ready_pods() -> set[str]:
    """Names of the ready, non-terminating API pods."""
    return {p["metadata"]["name"] for p in api_pods() if is_ready(p)}


def self_heal(replicas: int, settle: float) -> dict[str, Any]:
    """Delete one API pod under load; measure recovery and failed requests."""
    override = ParameterOverride()
    try:
        result = _self_heal(override, replicas, settle)
    finally:
        override.restore()
    return {**result, "override": override.report()}


def _self_heal(override: ParameterOverride, replicas: int, settle: float) -> dict[str, Any]:
    scale_s = override.apply(
        {"replicaCount": replicas}, lambda dep: dep["spec"]["replicas"] == replicas
    )
    before = ready_pods()
    if len(before) != replicas:
        raise RuntimeError(f"expected {replicas} ready pods, found {sorted(before)}")
    victim = sorted(before)[0]
    sampler, client = Sampler(), Client()
    sampler.start()
    client.start()
    time.sleep(settle)
    t_delete = client.now()
    kubectl("-n", SERVING_NS, "delete", "pod", victim, "--wait=false")

    def recovered() -> bool:
        current = ready_pods()
        return victim not in current and len(current) == replicas

    recovery = wait_until(recovered, timeout=600)
    t_ready = client.now()
    time.sleep(settle)
    probes = client.stop()
    footprint = sampler.stop()
    after = sorted(ready_pods())
    new_pods = [p for p in api_pods() if p["metadata"]["name"] in set(after) - before]
    return {
        "replicas": replicas,
        "scale_seconds": scale_s,
        "deleted_pod": victim,
        "delete_at_s": round(t_delete, 3),
        "ready_again_at_s": round(t_ready, 3),
        "seconds_until_ready": round(recovery, 2),
        "new_pods": [
            {"name": p["metadata"]["name"], "creation_to_ready_s": pod_ready_seconds(p)}
            for p in new_pods
        ],
        "client": {
            "interval_s": client.interval,
            "timeout_s": client.timeout,
            **summarise_probes(probes),
        },
        "footprint": footprint,
    }


def rollout(settle: float) -> dict[str, Any]:
    """Log level changed and changed back through Argo CD, with 2 replicas, under load."""
    override = ParameterOverride()
    try:
        result = _rollout(override, settle)
    finally:
        override.restore()
    return {**result, "override": override.report()}


def _rollout(override: ParameterOverride, settle: float) -> dict[str, Any]:
    scale_s = override.apply({"replicaCount": 2}, lambda dep: dep["spec"]["replicas"] == 2)
    level_before = container_env(get_deployment(), "LOG_LEVEL") or "INFO"
    new_level = "DEBUG" if level_before != "DEBUG" else "INFO"
    sampler, client = Sampler(), Client()
    sampler.start()
    client.start()
    time.sleep(settle)

    t_up = client.now()
    upgrade_s = override.apply(
        {"replicaCount": 2, "logLevel": new_level},
        lambda dep: container_env(dep, "LOG_LEVEL") == new_level,
    )
    t_up_done = client.now()
    time.sleep(settle)

    t_rb = client.now()
    rollback_s = override.apply(
        {"replicaCount": 2}, lambda dep: container_env(dep, "LOG_LEVEL") == level_before
    )
    t_rb_done = client.now()
    time.sleep(settle)
    probes = client.stop()
    footprint = sampler.stop()
    level_after = container_env(get_deployment(), "LOG_LEVEL")

    def window(a: float, b: float) -> dict[str, Any]:
        return summarise_probes([p for p in probes if a <= p.t < b])

    return {
        "replicas": 2,
        "scale_seconds": scale_s,
        "upgrade": {
            "change": f"logLevel {level_before} -> {new_level} (parameter override)",
            "seconds_until_rolled_out": upgrade_s,
            "start_s": round(t_up, 3),
            "end_s": round(t_up_done, 3),
            "client": window(t_up, t_up_done),
        },
        "rollback": {
            "change": f"logLevel override removed (back to {level_before} from Git)",
            "seconds_until_rolled_out": rollback_s,
            "start_s": round(t_rb, 3),
            "end_s": round(t_rb_done, 3),
            "client": window(t_rb, t_rb_done),
            "log_level_after": level_after,
        },
        "client_total": {
            "interval_s": client.interval,
            "timeout_s": client.timeout,
            **summarise_probes(probes),
        },
        "footprint": footprint,
    }


def gitops_drift(delta: int, limit: float, settle: float) -> dict[str, Any]:
    """Scale the Deployment by hand; seconds until Argo CD has restored the state in Git."""
    app = get_application()
    before = app_summary(app)
    if not synced_and_healthy(before):
        raise RuntimeError(f"Application is not Synced/Healthy before the drill: {before}")
    want = desired_state(app)["replicas"]
    if get_deployment()["spec"]["replicas"] != want:
        raise RuntimeError(f"Deployment does not have the {want} replicas of Git before the drill")
    target = max(0, want + delta)
    sampler, client = Sampler(), Client()
    sampler.start()
    client.start()
    time.sleep(settle)
    seen: dict[str, Any] = {"out_of_sync": False}
    gen0 = get_deployment()["metadata"]["generation"]

    t_scale = client.now()
    started = time.perf_counter()
    kubectl("-n", SERVING_NS, "scale", "deployment", RELEASE, f"--replicas={target}")

    def spec_restored() -> bool:
        # The scale and Argo CD's revert each bump the generation by one.
        dep = get_deployment()
        return dep["spec"]["replicas"] == want and dep["metadata"]["generation"] >= gen0 + 2

    def settled() -> bool:
        summary = app_summary(get_application())
        if summary["sync_status"] == "OutOfSync":
            seen["out_of_sync"] = True
        if (
            not synced_and_healthy(summary)
            or summary["operation_started"] == before["operation_started"]
        ):
            return False
        pods = api_pods(include_terminating=True)
        return (
            deployment_settled(get_deployment())
            and len(pods) == want
            and all(is_ready(p) for p in pods)
        )

    result: dict[str, Any] = {
        "replicas_in_git": want,
        "scaled_to": target,
        "limit_s": limit,
        "scale_at_s": round(t_scale, 3),
    }
    try:
        wait_until(spec_restored, limit, poll=0.25)
        result["seconds_until_spec_restored"] = round(time.perf_counter() - started, 2)
        wait_until(settled, max(1.0, limit - (time.perf_counter() - started)), poll=0.5)
        result["seconds_until_restored"] = round(time.perf_counter() - started, 2)
        result["ok"] = True
    except TimeoutError:
        result["ok"] = False
        result["error"] = f"Argo CD did not restore {want} replicas within {limit} s"
    result["restored_at_s"] = round(client.now(), 3)
    time.sleep(settle)
    probes = client.stop()
    footprint = sampler.stop()
    after = app_summary(get_application())
    result.update(
        {
            "out_of_sync_observed": seen["out_of_sync"],
            "self_heal_operation": {
                "started": after["operation_started"],
                "phase": after["operation_phase"],
                "message": after["operation_message"],
            },
            "application_after": {
                "sync_status": after["sync_status"],
                "health_status": after["health_status"],
                "synced_revision": after["synced_revision"],
            },
            "client": {
                "interval_s": client.interval,
                "timeout_s": client.timeout,
                **summarise_probes(probes),
            },
            "footprint": footprint,
        }
    )
    return result


def footprint(duration: float, interval: float) -> dict[str, Any]:
    """Sample the footprint for ``duration`` seconds without load."""
    sampler = Sampler(interval)
    sampler.start()
    time.sleep(duration)
    return {"duration_s": duration, **sampler.stop()}


_TOOK_RE = re.compile(r'"took":"([0-9.]+)(ms|s)"')


def etcd_slow_requests(log_text: str) -> dict[str, Any]:
    """Count and latency (s) of etcd's "apply request took too long" warnings."""
    took = []
    for line in log_text.splitlines():
        if "took too long" not in line:
            continue
        match = _TOOK_RE.search(line)
        if match:
            value = float(match.group(1))
            took.append(value / 1000 if match.group(2) == "ms" else value)
    return {"count": len(took), "seconds": percentiles(took)}


def control_plane() -> dict[str, Any]:
    """etcd slow requests since the etcd pod started and restarts of the kube-system pods."""
    etcd_log = kubectl("-n", "kube-system", "logs", f"etcd-{NODE_CONTAINER}").stdout
    pods = json.loads(kubectl("-n", "kube-system", "get", "pods", "-o", "json").stdout)["items"]
    restarts = {
        p["metadata"]["name"]: sum(
            c.get("restartCount", 0) for c in p["status"].get("containerStatuses", [])
        )
        for p in pods
    }
    started = min(p["metadata"]["creationTimestamp"] for p in pods)
    age_s = (datetime.now(UTC) - parse_ts(started)).total_seconds()
    return {
        "cluster_age_s": round(age_s),
        "etcd_slow_requests": etcd_slow_requests(etcd_log),
        "kube_system_restarts": restarts,
    }


# --------------------------------------------------------------------------- main
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Command-line interface."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("smoke")
    s.add_argument(
        "--expect-version",
        type=int,
        help="also require this model version (Git's model.version is always checked)",
    )
    h = sub.add_parser("self-heal")
    h.add_argument("--replicas", type=int, required=True)
    h.add_argument("--settle", type=float, default=5.0)
    r = sub.add_parser("rollout")
    r.add_argument("--settle", type=float, default=5.0)
    d = sub.add_parser("gitops-drift")
    d.add_argument("--delta", type=int, default=2, help="replicas added by hand (default 2)")
    d.add_argument("--limit", type=float, default=DRIFT_LIMIT_S, help="fail after this many s")
    d.add_argument("--settle", type=float, default=5.0)
    f = sub.add_parser("footprint")
    f.add_argument("--duration", type=float, default=60.0)
    f.add_argument("--interval", type=float, default=5.0)
    f.add_argument("--label", default="idle")
    c = sub.add_parser("control-plane")
    for parser in (s, h, r, d, f, c):
        parser.add_argument("--out", type=Path, help="write the JSON result here")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run one sub-command, print and optionally write its JSON result."""
    args = parse_args(argv)
    started = datetime.now(UTC)
    if args.command == "smoke":
        result = smoke(args.expect_version)
    elif args.command == "self-heal":
        result = self_heal(args.replicas, args.settle)
    elif args.command == "rollout":
        result = rollout(args.settle)
    elif args.command == "gitops-drift":
        result = gitops_drift(args.delta, args.limit, args.settle)
    elif args.command == "control-plane":
        result = control_plane()
    else:
        result = {"label": args.label, **footprint(args.duration, args.interval)}
    result = {
        "command": args.command,
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(UTC).isoformat(),
        "note": "timings taken on a shared machine while other jobs were running",
        **result,
    }
    text = json.dumps(result, indent=2, default=str)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if result.get("ok", True) else 1


if __name__ == "__main__":
    sys.exit(main())
