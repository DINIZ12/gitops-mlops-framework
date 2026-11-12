"""Smoke test and resilience checks of the kind cluster "mlops" (milestone M2).

Sub-commands (all talk to the cluster through the published loopback ports and
``kubectl --context kind-mlops``; each writes one JSON file with ``--out``):

``smoke``      MLflow health, S3 buckets, registry champion, model API ``/health``, ``/ready``,
               ``/version`` and one prediction (all must report ``--expect-version``), time
               from pod creation to ready, Pod Security admission of the serving namespace.
``self-heal``  with ``--replicas N``: delete one API pod while a client sends one request
               every 100 ms; seconds until the Deployment is fully ready again, failed requests.
``rollout``    with 2 replicas: ``helm upgrade`` with a harmless change (log level) and then
               ``helm rollback`` to the previous revision, the same client running throughout.
``control-plane``  etcd "took too long" warnings and kube-system restarts (health of the node).
``footprint``  memory and CPU of the node container (``docker stats``) and of every pod
               container (``crictl stats`` inside the node) for ``--duration`` seconds.

``self-heal`` and ``rollout`` also sample the footprint while they run. The client opens a new
connection for every request, so each one is routed by the Service afresh.

Usage (repository root)::

    uv run python scripts/cluster_smoke.py smoke --expect-version 1 --out reports/cluster/smoke.json
    uv run python scripts/cluster_smoke.py self-heal --replicas 2 --out reports/cluster/heal.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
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
RELEASE = "model-api"
API_SELECTOR = "app.kubernetes.io/name=model-api"
MLFLOW_URI = "http://127.0.0.1:15000"
S3_URI = "http://127.0.0.1:18333"
API_URI = "http://127.0.0.1:18000"
MODEL_NAME = "nyc-green-duration"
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


def helm(*args: str) -> subprocess.CompletedProcess[str]:
    """helm pinned to the kind context and the serving namespace."""
    return sh([find_tool("helm"), *args, "-n", SERVING_NS, "--kube-context", CONTEXT])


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


def smoke(expect_version: int) -> dict[str, Any]:
    """All smoke checks; ``ok`` only if every one passed."""
    import requests

    expected = str(expect_version)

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

    def registry() -> dict[str, Any]:
        os.environ.setdefault("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", "false")
        from mlflow import MlflowClient

        client = MlflowClient(tracking_uri=MLFLOW_URI, registry_uri=MLFLOW_URI)
        mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
        if str(mv.version) != expected:
            raise AssertionError(f"@champion is version {mv.version}, expected {expected}")
        return {"champion_version": str(mv.version), "run_id": mv.run_id}

    def api_health() -> dict[str, Any]:
        resp = requests.get(f"{API_URI}/health", timeout=5)
        resp.raise_for_status()
        ready = requests.get(f"{API_URI}/ready", timeout=5)
        ready.raise_for_status()
        return {"health": resp.json(), "ready": ready.json()}

    def api_version() -> dict[str, Any]:
        body = requests.get(f"{API_URI}/version", timeout=5).json()
        model = body.get("model", {})
        if str(model.get("version")) != expected or model.get("name") != MODEL_NAME:
            raise AssertionError(f"/version serves {model.get('name')} v{model.get('version')}")
        return {"version": body}

    def api_predict() -> dict[str, Any]:
        started = time.perf_counter()
        resp = requests.post(f"{API_URI}/v1/predict", json={"trips": [SAMPLE_TRIP]}, timeout=10)
        latency = round((time.perf_counter() - started) * 1000, 2)
        resp.raise_for_status()
        body = resp.json()
        served = body["model"]["version"]
        if str(served) != expected:
            raise AssertionError(f"prediction served by version {served}, expected {expected}")
        return {"request": SAMPLE_TRIP, "response": body, "latency_ms": latency}

    def pods() -> dict[str, Any]:
        items = api_pods()
        if not items or not all(is_ready(p) for p in items):
            raise AssertionError("not every model API pod is ready")
        return {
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
            ]
        }

    def pod_security() -> dict[str, Any]:
        labels = json.loads(kubectl("get", "ns", SERVING_NS, "-o", "json").stdout)["metadata"][
            "labels"
        ]
        enforce = labels.get("pod-security.kubernetes.io/enforce")
        if enforce != "restricted":
            raise AssertionError(f"serving namespace enforce label is {enforce}")
        relabel = kubectl(
            "label",
            "--dry-run=server",
            "--overwrite",
            "ns",
            SERVING_NS,
            "pod-security.kubernetes.io/enforce=restricted",
        )
        violations = [
            ln for ln in relabel.stderr.splitlines() if "violate" in ln or "Warning" in ln
        ]
        if violations:
            raise AssertionError(f"running pods violate 'restricted': {violations}")
        bad = kubectl(
            "-n",
            SERVING_NS,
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
            raise AssertionError(f"a privileged pod was not rejected: {bad.stdout} {bad.stderr}")
        return {
            "enforce": labels.get("pod-security.kubernetes.io/enforce"),
            "running_pods_admitted": True,
            "relabel_dry_run_warnings": violations,
            "privileged_pod_rejected": rejected,
            "rejection_message": bad.stderr.strip()[:400],
        }

    checks = [
        check("mlflow_health", mlflow_health),
        check("s3_buckets", s3_buckets),
        check("registry_champion", registry),
        check("api_health_ready", api_health),
        check("api_version", api_version),
        check("api_predict", api_predict),
        check("api_pods", pods),
        check("pod_security", pod_security),
    ]
    return {"ok": all(c["ok"] for c in checks), "expect_version": expected, "checks": checks}


# --------------------------------------------------------------------------- resilience
def wait_until(predicate: Callable[[], bool], timeout: float, poll: float = 0.5) -> float:
    """Seconds until ``predicate`` is true; raise TimeoutError otherwise."""
    started = time.perf_counter()
    while time.perf_counter() - started < timeout:
        if predicate():
            return time.perf_counter() - started
        time.sleep(poll)
    raise TimeoutError(f"condition not met within {timeout} s")


def set_release(**values: Any) -> float:
    """``helm upgrade --reuse-values --set k=v --wait``; returns the seconds it took."""
    args = [
        "upgrade",
        RELEASE,
        str(REPO_ROOT / "deploy" / "charts" / "model-api"),
        "--reuse-values",
        "--wait",
        "--timeout",
        "10m",
    ]
    for key, value in values.items():
        args += ["--set", f"{key}={value}"]
    started = time.perf_counter()
    helm(*args)
    return round(time.perf_counter() - started, 2)


def ready_pods() -> set[str]:
    """Names of the ready, non-terminating API pods."""
    return {p["metadata"]["name"] for p in api_pods() if is_ready(p)}


def self_heal(replicas: int, settle: float) -> dict[str, Any]:
    """Delete one API pod under load; measure recovery and failed requests."""
    scale_s = set_release(replicaCount=replicas)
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
        "scale_helm_seconds": scale_s,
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
    """helm upgrade (log level) then helm rollback, with 2 replicas, under load."""
    scale_s = set_release(replicaCount=2)
    before_rev = json.loads(helm("status", RELEASE, "-o", "json").stdout)["version"]
    values = json.loads(helm("get", "values", RELEASE, "-o", "json").stdout)
    new_level = "DEBUG" if values.get("logLevel", "INFO") != "DEBUG" else "INFO"
    sampler, client = Sampler(), Client()
    sampler.start()
    client.start()
    time.sleep(settle)

    t_up = client.now()
    upgrade_helm_s = set_release(logLevel=new_level)
    t_up_done = client.now()
    upgraded_rev = json.loads(helm("status", RELEASE, "-o", "json").stdout)["version"]
    time.sleep(settle)

    t_rb = client.now()
    started = time.perf_counter()
    helm("rollback", RELEASE, str(before_rev), "--wait", "--timeout", "10m")
    kubectl("-n", SERVING_NS, "rollout", "status", f"deployment/{RELEASE}", "--timeout=600s")
    rollback_s = round(time.perf_counter() - started, 2)
    t_rb_done = client.now()
    time.sleep(settle)
    probes = client.stop()
    footprint = sampler.stop()
    final = json.loads(helm("get", "values", RELEASE, "-o", "json").stdout)

    def window(a: float, b: float) -> dict[str, Any]:
        return summarise_probes([p for p in probes if a <= p.t < b])

    return {
        "replicas": 2,
        "scale_helm_seconds": scale_s,
        "revision_before": before_rev,
        "upgrade": {
            "change": f"logLevel -> {new_level}",
            "revision": upgraded_rev,
            "seconds": upgrade_helm_s,
            "start_s": round(t_up, 3),
            "end_s": round(t_up_done, 3),
            "client": window(t_up, t_up_done),
        },
        "rollback": {
            "to_revision": before_rev,
            "seconds_until_ready": rollback_s,
            "start_s": round(t_rb, 3),
            "end_s": round(t_rb_done, 3),
            "client": window(t_rb, t_rb_done),
            "log_level_after": final.get("logLevel"),
        },
        "client_total": {
            "interval_s": client.interval,
            "timeout_s": client.timeout,
            **summarise_probes(probes),
        },
        "footprint": footprint,
    }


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
    s.add_argument("--expect-version", type=int, required=True)
    h = sub.add_parser("self-heal")
    h.add_argument("--replicas", type=int, required=True)
    h.add_argument("--settle", type=float, default=5.0)
    r = sub.add_parser("rollout")
    r.add_argument("--settle", type=float, default=5.0)
    f = sub.add_parser("footprint")
    f.add_argument("--duration", type=float, default=60.0)
    f.add_argument("--interval", type=float, default=5.0)
    f.add_argument("--label", default="idle")
    c = sub.add_parser("control-plane")
    for parser in (s, h, r, f, c):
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
