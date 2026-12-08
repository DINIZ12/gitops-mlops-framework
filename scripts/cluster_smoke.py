"""Smoke test and resilience checks of the kind cluster "mlops".

The model API is deployed by Argo CD (Application ``argocd/model-api``) from Git. Sub-commands
(all talk to the cluster through the published loopback ports and
``kubectl --context kind-mlops``; each writes one JSON file with ``--out``):

``smoke``      MLflow health, S3 buckets, the served version in the registry, the Argo CD
               Application (``Synced``, ``Healthy``, synced revision = head of the tracked
               revision on GitHub), every API pod runs ``<image.repository>@<image.digest>`` of
               the values file at that revision, ``/health``, ``/ready``, ``/version`` and one
               prediction serve ``model.version`` of that file (and ``--expect-version``), time
               from pod creation to ready, Pod Security admission of ``serving`` and ``argocd``;
               then the platform: the other Applications, Prometheus (model API target up),
               Alertmanager, Grafana (login required), Pushgateway (a pushed metric reaches
               Prometheus and is deleted again), Mailpit, ``kubectl top``, the predictions-writer
               key, anonymous reads of ``tlc-mirror`` from a pod, Pod Security of ``monitoring``.
``alert-mail`` post a test alert to Alertmanager, wait for its e-mail (and the "resolved" one)
               in Mailpit, check subject, sender and recipient, delete the test messages.
``self-heal``  with ``--replicas N``: delete one API pod while a client sends one request
               every 100 ms; seconds until the Deployment is fully ready again, failed requests.
``rollout``    with 2 replicas: a harmless change (log level) and back, the same client
               running throughout.
``gitops-drift``  scale the Deployment by hand (``kubectl scale``) and measure the seconds until
               Argo CD has restored the state in Git; the same client running throughout.
``airflow``    only the Airflow checks of ``smoke``: the Application ``airflow`` (Synced and
               Healthy at the head of its revision, git-sync on the same revision), login (an
               unauthenticated call and a wrong password are refused), the DAG list holds
               ``cluster_smoke`` without import errors, a REST-triggered run of it succeeds,
               its XCom holds the ``mlops info`` JSON, its pods ran the digest of
               ``dags/pipeline_images.json`` (seconds per task, pod start overhead), the
               ``pipeline`` account cannot list Secrets or create pods, the StatsD target is up
               and the run's metric arrives, promotion enabled or disabled (Secret github-app).
``airflow-alert``  run a DAG that always fails (``--dag-id``; it exists only on a test
               branch) and measure until AirflowDagRunFailed fires and its e-mail is in Mailpit.
``control-plane``  etcd "took too long" warnings and kube-system restarts (health of the node).
``footprint``  memory and CPU of the node container (``docker stats``) and of every pod
               container (``crictl stats`` inside the node) for ``--duration`` seconds, with
               totals per namespace.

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
import contextlib
import json
import os
import posixpath
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Iterator, Sequence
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
MONITORING_NS = "monitoring"
CORE_NS = "mlops-core"
APP_NAME = "model-api"  # Argo CD Application = Helm release = Deployment name
RELEASE = "model-api"
API_SELECTOR = "app.kubernetes.io/name=model-api"
MLFLOW_URI = "http://127.0.0.1:15000"
S3_URI = "http://127.0.0.1:18333"
API_URI = "http://127.0.0.1:18000"
ARGOCD_URI = "http://127.0.0.1:18080"
PROMETHEUS_URI = "http://127.0.0.1:19090"
GRAFANA_URI = "http://127.0.0.1:13000"
MAILPIT_URI = "http://127.0.0.1:18025"
# In-cluster services reached through the API server's service proxy (no host port).
SERVICE_PROXY = f"/api/v1/namespaces/{MONITORING_NS}/services"
ALERTMANAGER_PROXY = f"{SERVICE_PROXY}/http:kube-prometheus-stack-alertmanager:9093/proxy"
PUSHGATEWAY_PROXY = f"{SERVICE_PROXY}/http:pushgateway:9091/proxy"
S3_IN_CLUSTER = f"http://seaweedfs.{CORE_NS}.svc.cluster.local:8333"
# The Applications next to model-api (scripts/cluster_bootstrap.py applies them in this order).
PLATFORM_APPS = (
    "metrics-server",
    "kube-prometheus-stack",
    "pushgateway",
    "airflow",
    "mailpit",
    "monitoring-config",
)
DASHBOARD_UIDS = ("mlops-model-api", "mlops-cluster-resources", "mlops-airflow")
# Airflow (deploy/argocd/apps/airflow.yaml, deploy/kind/airflow-values.yaml, dags/).
REPO_URL = "https://github.com/DINIZ12/gitops-mlops-framework.git"
AIRFLOW_APP = "airflow"
AIRFLOW_URI = "http://127.0.0.1:18081"
MLFLOW_IN_CLUSTER = f"http://mlflow.{CORE_NS}.svc.cluster.local:5000"
SMOKE_DAG = "cluster_smoke"
DAGRUN_SUCCESS_METRIC = "airflow_dagrun_duration_count"
POD_TASKS = ("mlops_info", "list_raw_months", "mlflow_registry")
SMOKE_RUN_LIMIT_S = 900.0
ALERT_DRILL_DAG = "alert_drill_fail"
PIPELINE_SA = "pipeline"
SCHEDULER_SA = "airflow-scheduler"
GIT_SYNC_PARAMETERS = ("dags.gitSync.ref", "dags.gitSync.branch")
GIT_SYNC_REVISION_ENV = ("GITSYNC_REF", "GIT_SYNC_BRANCH", "GIT_SYNC_REV", "GITSYNC_REV")
#: Expected ``kubectl auth can-i`` answers, keyed "<account> <verb> <resource> <namespace>"
#: (brief D27): the pipeline account may only read the model API's Rollout and list
#: ReplicaSets in serving; the scheduler runs pods in mlops-core only and reads no Secret.
RBAC_EXPECTED = {
    "pipeline list secrets mlops-core": False,
    "pipeline get secrets mlops-core": False,
    "pipeline create pods mlops-core": False,
    "pipeline create pods serving": False,
    "pipeline get rollouts.argoproj.io/model-api serving": True,
    "pipeline get rollouts.argoproj.io/other serving": False,
    "pipeline list replicasets.apps serving": True,
    "pipeline patch deployments.apps serving": False,
    "scheduler create pods mlops-core": True,
    "scheduler delete pods mlops-core": True,
    "scheduler get pods/log mlops-core": True,
    "scheduler create pods/exec mlops-core": True,
    "scheduler create pods serving": False,
    "scheduler list secrets mlops-core": False,
}
ALERT_FROM = "alertmanager@mlops.local"
ALERT_TO = "operator@mlops.local"
ALERT_MAIL_LIMIT_S = 180.0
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
    "predictions",
    "monitoring",
    "tlc-mirror",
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


def app_sources(app: dict[str, Any]) -> list[dict[str, Any]]:
    """The sources of an Application (``spec.sources``, or the single ``spec.source``)."""
    spec = app.get("spec") or {}
    if spec.get("sources"):
        return list(spec["sources"])
    return [spec["source"]] if spec.get("source") else []


def app_revisions(app: dict[str, Any]) -> list[str | None]:
    """Synced revision per source, in source order (multi-source: ``status.sync.revisions``)."""
    sync = (app.get("status") or {}).get("sync") or {}
    if sync.get("revisions"):
        return list(sync["revisions"])
    return [sync.get("revision")]


def app_overview(app: dict[str, Any]) -> dict[str, Any]:
    """Sync, health and revisions of any Application (one or several sources)."""
    status = app.get("status") or {}
    op = status.get("operationState") or {}
    return {
        "name": (app.get("metadata") or {}).get("name"),
        "sync_status": (status.get("sync") or {}).get("status"),
        "health_status": (status.get("health") or {}).get("status"),
        "revisions": app_revisions(app),
        "target_revisions": [s.get("targetRevision") for s in app_sources(app)],
        "operation_phase": op.get("phase"),
        "operation_message": (op.get("message") or "")[:300],
        "conditions": [
            f"{c.get('type')}: {c.get('message', '')[:200]}" for c in status.get("conditions", [])
        ],
    }


def synced_at(app: dict[str, Any], repo_url: str, sha: str) -> bool:
    """Synced and Healthy, and every source of ``repo_url`` synced at commit ``sha``."""
    overview = app_overview(app)
    if overview["sync_status"] != "Synced" or overview["health_status"] != "Healthy":
        return False
    revisions = overview["revisions"]
    own = [i for i, s in enumerate(app_sources(app)) if s.get("repoURL") == repo_url]
    return bool(own) and all(i < len(revisions) and revisions[i] == sha for i in own)


def namespace_totals(containers: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Sum of the mean working set (MiB) and mean CPU (% of one core) per namespace."""
    totals: dict[str, dict[str, Any]] = {}
    for c in containers:
        ns = c.get("namespace") or "unknown"
        entry = totals.setdefault(ns, {"mem_mib_mean": 0.0, "cpu_pct_mean": 0.0, "containers": 0})
        entry["containers"] += 1
        entry["mem_mib_mean"] += (c.get("mem_mib") or {}).get("mean") or 0.0
        entry["cpu_pct_mean"] += (c.get("cpu_pct") or {}).get("mean") or 0.0
    return {
        ns: {
            **v,
            "mem_mib_mean": round(v["mem_mib_mean"], 1),
            "cpu_pct_mean": round(v["cpu_pct_mean"], 2),
        }
        for ns, v in sorted(totals.items())
    }


def target_summary(targets: Sequence[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Active Prometheus targets counted by job and health (``/api/v1/targets``)."""
    out: dict[str, dict[str, int]] = {}
    for t in targets:
        job = (t.get("labels") or {}).get("job", "?")
        health = t.get("health", "unknown")
        out.setdefault(job, {})
        out[job][health] = out[job].get(health, 0) + 1
    return dict(sorted(out.items()))


def mail_matches(message: dict[str, Any], alertname: str) -> bool:
    """A Mailpit message summary whose subject names ``alertname``."""
    return alertname in (message.get("Subject") or "")


def mail_check(message: dict[str, Any], status: str) -> list[str]:
    """Problems of an alert e-mail (Mailpit message summary): subject status, from, to."""
    problems = []
    subject = message.get("Subject") or ""
    if f"[{status}" not in subject:
        problems.append(f"subject {subject!r} does not start with [{status}")
    sender = (message.get("From") or {}).get("Address")
    if sender != ALERT_FROM:
        problems.append(f"from {sender!r}, expected {ALERT_FROM}")
    recipients = [r.get("Address") for r in message.get("To") or []]
    if recipients != [ALERT_TO]:
        problems.append(f"to {recipients}, expected [{ALERT_TO}]")
    return problems


def test_alert(alertname: str, drill_id: str, starts: datetime, ends: datetime) -> dict[str, Any]:
    """One alert for Alertmanager's ``POST /api/v2/alerts``."""
    return {
        "labels": {"alertname": alertname, "severity": "info", "drill_id": drill_id},
        "annotations": {
            "summary": "Alert e-mail drill (test alert, no action needed)",
            "description": f"Posted by scripts/cluster_smoke.py alert-mail, drill {drill_id}.",
        },
        "startsAt": starts.isoformat().replace("+00:00", "Z"),
        "endsAt": ends.isoformat().replace("+00:00", "Z"),
        "generatorURL": "http://127.0.0.1/cluster_smoke/alert-mail",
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
    cmd: Sequence[str], *, check: bool = True, timeout: float = 900, input_text: str | None = None
) -> subprocess.CompletedProcess[str]:
    """Run a command without a shell and capture text output."""
    proc = subprocess.run(
        list(cmd),
        input=input_text,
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


def kube_raw(verb: str, path: str, body: bytes | None = None) -> str:
    """``kubectl get|create|delete --raw <path>`` (API server, e.g. a service proxy path)."""
    if body is None:
        return kubectl(verb, "--raw", path).stdout
    with tempfile.TemporaryDirectory(prefix="mlops-smoke-") as tmp:
        payload = Path(tmp) / "body"
        payload.write_bytes(body)
        return kubectl(verb, "--raw", path, "-f", str(payload)).stdout


def get_app(name: str) -> dict[str, Any]:
    """An Argo CD Application object by name."""
    return json.loads(kubectl("-n", ARGOCD_NS, "get", "application", name, "-o", "json").stdout)


def s3_client(access_key: str, secret_key: str, region: str = "us-east-1") -> Any:
    """boto3 S3 client for the object store's host port (path-style addressing)."""
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=S3_URI,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name=region,
        config=Config(s3={"addressing_style": "path"}, retries={"max_attempts": 2}),
    )


def prom_query(expr: str) -> list[dict[str, Any]]:
    """Instant query against Prometheus on its host port; the result vector."""
    import requests

    resp = requests.get(f"{PROMETHEUS_URI}/api/v1/query", params={"query": expr}, timeout=10)
    resp.raise_for_status()
    body = resp.json()
    if body.get("status") != "success":
        raise RuntimeError(f"Prometheus query failed: {body}")
    return body["data"]["result"]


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
            "namespaces": namespace_totals(per_container),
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


# --------------------------------------------------------------------------- platform checks
def poll(fn: Callable[[], Any], timeout: float, poll_s: float = 2.0) -> tuple[Any, float]:
    """Call ``fn`` until it returns a truthy value; (value, seconds). TimeoutError otherwise."""
    started = time.perf_counter()
    last_error = ""
    while time.perf_counter() - started < timeout:
        try:
            value = fn()
            if value:
                return value, round(time.perf_counter() - started, 2)
        except Exception as exc:  # retried until the timeout
            last_error = f"{type(exc).__name__}: {exc}"[:300]
        time.sleep(poll_s)
    raise TimeoutError(f"not reached within {timeout} s {last_error}".strip())


def check_platform_applications(want: dict[str, Any]) -> dict[str, Any]:
    """Every platform Application is Synced and Healthy at the head of its own revision.

    Each Application may track another revision (a branch under test): the head of each
    revision is looked up on GitHub; the model API's (``want``) is reused when it is the same.
    """
    repo = want["repo_url"]
    heads = {want["target_revision"]: want["head_sha"]}
    apps, bad = {}, []
    for name in PLATFORM_APPS:
        app = get_app(name)
        revision = own_revision(app, repo) or want["target_revision"]
        if revision not in heads:
            heads[revision] = remote_head(repo, revision)
        apps[name] = {**app_overview(app), "head_sha": heads[revision]}
        if not synced_at(app, repo, heads[revision]):
            bad.append(name)
    if bad:
        raise AssertionError(f"not Synced/Healthy at their heads: {[apps[n] for n in bad]}")
    return {"head_sha": want["head_sha"], "heads": heads, "applications": apps}


def check_prometheus() -> dict[str, Any]:
    """Prometheus is ready and scrapes every model API pod (target health "up")."""
    import requests

    ready = requests.get(f"{PROMETHEUS_URI}/-/ready", timeout=10)
    ready.raise_for_status()

    def api_targets() -> list[dict[str, Any]] | None:
        resp = requests.get(f"{PROMETHEUS_URI}/api/v1/targets?state=active", timeout=10)
        resp.raise_for_status()
        active = resp.json()["data"]["activeTargets"]
        api = [
            t
            for t in active
            if t["labels"].get("job") == "model-api" and t["labels"].get("namespace") == SERVING_NS
        ]
        state["targets"] = active
        return api if api and all(t["health"] == "up" for t in api) else None

    state: dict[str, Any] = {}
    api, seconds = poll(api_targets, 240, 5)
    return {
        "ready": ready.text.strip(),
        "model_api_targets": [
            {k: t["labels"].get(k) for k in ("pod", "instance", "mlops_framework_model_version")}
            | {"health": t["health"]}
            for t in api
        ],
        "seconds_until_model_api_up": seconds,
        "targets_by_job": target_summary(state["targets"]),
    }


def check_alertmanager() -> dict[str, Any]:
    """Alertmanager answers /-/ready (service proxy) and Prometheus sends alerts to it."""
    import requests

    ready = kube_raw("get", f"{ALERTMANAGER_PROXY}/-/ready").strip()
    resp = requests.get(f"{PROMETHEUS_URI}/api/v1/alertmanagers", timeout=10)
    resp.raise_for_status()
    active = resp.json()["data"]["activeAlertmanagers"]
    if not active:
        raise AssertionError("Prometheus has no active Alertmanager")
    return {"ready": ready, "prometheus_alertmanagers": [a["url"] for a in active]}


def check_grafana() -> dict[str, Any]:
    """Grafana is healthy, refuses anonymous API calls, and the admin login sees the dashboards."""
    import requests

    env = read_env(ENV_FILE)
    health = requests.get(f"{GRAFANA_URI}/api/health", timeout=10)
    health.raise_for_status()
    anonymous = requests.get(f"{GRAFANA_URI}/api/search", timeout=10)
    if anonymous.status_code != 401:
        raise AssertionError(f"anonymous /api/search answered {anonymous.status_code}, not 401")
    auth = (env["GRAFANA_ADMIN_USER"], env["GRAFANA_ADMIN_PASSWORD"])
    wrong = requests.get(f"{GRAFANA_URI}/api/search", auth=(auth[0], "wrong-password"), timeout=10)
    if wrong.status_code != 401:
        raise AssertionError(f"a wrong password answered {wrong.status_code}, not 401")

    def dashboards() -> list[str] | None:
        resp = requests.get(f"{GRAFANA_URI}/api/search?type=dash-db", auth=auth, timeout=10)
        resp.raise_for_status()
        uids = sorted(d["uid"] for d in resp.json())
        return uids if set(DASHBOARD_UIDS) <= set(uids) else None

    uids, seconds = poll(dashboards, 180, 5)
    return {
        "health": health.json(),
        "anonymous_status": anonymous.status_code,
        "wrong_password_status": wrong.status_code,
        "admin_login": "ok",
        "dashboards": uids,
        "seconds_until_dashboards": seconds,
    }


def check_pushgateway() -> dict[str, Any]:
    """A metric pushed to the Pushgateway shows up in Prometheus and is deleted again."""
    ready = kube_raw("get", f"{PUSHGATEWAY_PROXY}/-/ready").strip()
    job, instance = "mlops_smoke_test", f"smoke-{uuid.uuid4().hex[:8]}"
    group = f"{PUSHGATEWAY_PROXY}/metrics/job/{job}/instance/{instance}"
    value = int(time.time())
    body = (
        "# TYPE mlops_smoke_test_pushed gauge\n"
        f'mlops_smoke_test_pushed{{check="pushgateway"}} {value}\n'
    ).encode()
    query = f'mlops_smoke_test_pushed{{job="{job}", instance="{instance}"}}'
    kube_raw("create", group, body)
    try:
        found, seen_s = poll(lambda: prom_query(query), 120, 2)
    finally:
        kube_raw("delete", group)
    groups = json.loads(kube_raw("get", f"{PUSHGATEWAY_PROXY}/api/v1/metrics"))["data"]
    left = [g for g in groups if g.get("labels", {}).get("instance") == instance]
    if left:
        raise AssertionError(f"the test group is still on the Pushgateway: {left}")
    _, gone_s = poll(lambda: not prom_query(query), 120, 2)
    return {
        "ready": ready,
        "pushed": {"job": job, "instance": instance, "value": value},
        "seen_in_prometheus": [r["value"][1] for r in found],
        "seconds_push_to_prometheus": seen_s,
        "deleted_from_pushgateway": True,
        "seconds_delete_to_gone_in_prometheus": gone_s,
    }


def check_mailpit() -> dict[str, Any]:
    """The Mailpit API answers on its host port (no login)."""
    import requests

    info = requests.get(f"{MAILPIT_URI}/api/v1/info", timeout=10)
    info.raise_for_status()
    body = info.json()
    messages = requests.get(f"{MAILPIT_URI}/api/v1/messages?limit=1", timeout=10)
    messages.raise_for_status()
    return {"version": body.get("Version"), "messages_total": messages.json().get("total")}


def check_metrics_server() -> dict[str, Any]:
    """``kubectl top`` works (metrics-server serves the resource-metrics API)."""

    def top() -> list[str] | None:
        out = kubectl("top", "pods", "-n", SERVING_NS, "--no-headers", check=False)
        lines = [ln for ln in out.stdout.splitlines() if ln.strip()]
        return lines if out.returncode == 0 and lines else None

    pods, seconds = poll(top, 180, 5)
    node = kubectl("top", "node", "--no-headers").stdout.split()
    return {"top_pods_serving": pods, "top_node": node, "seconds_until_available": seconds}


def check_predictions_writer() -> dict[str, Any]:
    """The predictions-writer key may write and list in "predictions" and nothing else."""
    from botocore.exceptions import ClientError

    env = read_env(ENV_FILE)
    writer = s3_client(
        env["PREDICTIONS_WRITER_ACCESS_KEY_ID"],
        env["PREDICTIONS_WRITER_SECRET_ACCESS_KEY"],
        env.get("S3_REGION", "us-east-1"),
    )
    key = f"_smoke/{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')}.txt"
    writer.put_object(Bucket="predictions", Key=key, Body=b"cluster smoke test\n")
    listed = [
        o["Key"]
        for o in writer.list_objects_v2(Bucket="predictions", Prefix="_smoke/").get("Contents", [])
    ]
    if key not in listed:
        raise AssertionError(f"{key} not listed in predictions: {listed}")
    refused = {}
    for name, call in (
        ("put raw", lambda: writer.put_object(Bucket="raw", Key=key, Body=b"x")),
        ("list raw", lambda: writer.list_objects_v2(Bucket="raw", MaxKeys=1)),
        ("put tlc-mirror", lambda: writer.put_object(Bucket="tlc-mirror", Key=key, Body=b"x")),
        ("get predictions", lambda: writer.get_object(Bucket="predictions", Key=key)),
    ):
        try:
            call()
            refused[name] = None
        except ClientError as exc:
            refused[name] = exc.response["Error"]["Code"]
    writer.delete_object(Bucket="predictions", Key=key)
    allowed = [n for n, code in refused.items() if code is None]
    if allowed:
        raise AssertionError(f"the predictions-writer key was allowed: {allowed}")
    return {"written_and_listed": key, "refused": refused, "test_object_deleted": True}


PROBE_SCRIPT = """
import json, urllib.error, urllib.request
base = {base!r}

def call(method, path):
    req = urllib.request.Request(base + path, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = resp.read().decode("utf-8", "replace") if method == "GET" else None
            return {{"status": resp.status, "length": resp.headers.get("Content-Length"),
                    "etag": resp.headers.get("ETag"),
                    "last_modified": resp.headers.get("Last-Modified"), "body": body}}
    except urllib.error.HTTPError as exc:
        return {{"status": exc.code}}

print(json.dumps({{
    "head": call("HEAD", {mirror_path!r}),
    "get": call("GET", {mirror_path!r}),
    "list_mirror": {{"status": call("GET", "/tlc-mirror/?list-type=2&max-keys=1")["status"]}},
    "get_other": call("GET", "/raw/_smoke/probe.txt"),
    "list_other": call("GET", "/raw/?list-type=2&max-keys=1"),
    "put_mirror": call("PUT", "/tlc-mirror/_smoke/anonymous-put.txt"),
}}))
"""


def probe_pod(name: str, image: str, script: str) -> dict[str, Any]:
    """A short-lived pod (namespace mlops-core, restricted security context) running Python."""
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": name,
            "namespace": CORE_NS,
            "labels": {
                "app.kubernetes.io/name": "smoke-probe",
                "app.kubernetes.io/part-of": "mlops-framework",
            },
        },
        "spec": {
            "restartPolicy": "Never",
            "activeDeadlineSeconds": 180,
            "automountServiceAccountToken": False,
            "securityContext": {
                "runAsNonRoot": True,
                "runAsUser": 10001,
                "runAsGroup": 10001,
                "seccompProfile": {"type": "RuntimeDefault"},
            },
            "containers": [
                {
                    "name": "probe",
                    "image": image,
                    "imagePullPolicy": "IfNotPresent",
                    "command": ["python", "-c", script],
                    "resources": {
                        "requests": {"cpu": "10m", "memory": "32Mi"},
                        "limits": {"cpu": "200m", "memory": "128Mi"},
                    },
                    "securityContext": {
                        "allowPrivilegeEscalation": False,
                        "readOnlyRootFilesystem": True,
                        "capabilities": {"drop": ["ALL"]},
                    },
                }
            ],
        },
    }


def check_tlc_mirror_anonymous() -> dict[str, Any]:
    """Anonymous HTTP HEAD and GET on "tlc-mirror" work from a pod; other buckets refuse."""
    env = read_env(ENV_FILE)
    admin = s3_client(
        env["S3_ACCESS_KEY_ID"], env["S3_SECRET_ACCESS_KEY"], env.get("S3_REGION", "us-east-1")
    )
    key = "_smoke/probe.txt"
    content = f"tlc-mirror smoke probe {datetime.now(UTC).isoformat()}\n"
    admin.put_object(Bucket="tlc-mirror", Key=key, Body=content.encode())
    image = json.loads(kubectl("-n", CORE_NS, "get", "deployment", "mlflow", "-o", "json").stdout)[
        "spec"
    ]["template"]["spec"]["containers"][0]["image"]
    name = f"tlc-mirror-probe-{uuid.uuid4().hex[:6]}"
    script = PROBE_SCRIPT.format(base=S3_IN_CLUSTER, mirror_path=f"/tlc-mirror/{key}")
    manifest = json.dumps(probe_pod(name, image, script))
    try:
        sh([find_tool("kubectl"), "--context", CONTEXT, "apply", "-f", "-"], input_text=manifest)
        kubectl(
            "-n",
            CORE_NS,
            "wait",
            "--for=jsonpath={.status.phase}=Succeeded",
            f"pod/{name}",
            "--timeout=150s",
        )
        result = json.loads(kubectl("-n", CORE_NS, "logs", name).stdout.strip().splitlines()[-1])
    finally:
        kubectl(
            "-n", CORE_NS, "delete", "pod", name, "--ignore-not-found", "--wait=false", check=False
        )
        admin.delete_object(Bucket="tlc-mirror", Key=key)
    problems = []
    if result["head"].get("status") != 200 or result["head"].get("length") != str(len(content)):
        problems.append(f"HEAD {result['head']}")
    if result["get"].get("status") != 200 or result["get"].get("body") != content:
        problems.append(f"GET {result['get']}")
    if result["list_mirror"]["status"] != 200:
        problems.append(f"list tlc-mirror {result['list_mirror']}")
    for refused in ("get_other", "list_other", "put_mirror"):
        if result[refused].get("status") != 403:
            problems.append(f"{refused} not refused: {result[refused]}")
    if problems:
        raise AssertionError("; ".join(problems))
    result["get"]["body"] = result["get"]["body"].strip()
    return {
        "pod": name,
        "namespace": CORE_NS,
        "image": image,
        "in_cluster_url": S3_IN_CLUSTER,
        **result,
    }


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

    def pod_security(namespace: str, level: str = "restricted") -> Callable[[], dict[str, Any]]:
        def run_check() -> dict[str, Any]:
            labels = json.loads(kubectl("get", "ns", namespace, "-o", "json").stdout)["metadata"][
                "labels"
            ]
            enforce = labels.get("pod-security.kubernetes.io/enforce")
            if enforce != level:
                raise AssertionError(f"{namespace} namespace enforce label is {enforce}")
            relabel = kubectl(
                "label",
                "--dry-run=server",
                "--overwrite",
                "ns",
                namespace,
                f"pod-security.kubernetes.io/enforce={level}",
            )
            violations = [
                ln for ln in relabel.stderr.splitlines() if "violate" in ln or "Warning" in ln
            ]
            if violations:
                raise AssertionError(f"running pods violate '{level}': {violations}")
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
        # ---- platform of M3 (monitoring stack, object-store identities)
        check("platform_applications", lambda: check_platform_applications(desired())),
        check("prometheus", check_prometheus),
        check("alertmanager", check_alertmanager),
        check("grafana", check_grafana),
        check("pushgateway", check_pushgateway),
        check("mailpit_api", check_mailpit),
        check("metrics_server", check_metrics_server),
        check("predictions_writer", check_predictions_writer),
        check("tlc_mirror_anonymous", check_tlc_mirror_anonymous),
        check("pod_security_monitoring", pod_security(MONITORING_NS, "baseline")),
        # ---- Airflow and pipeline pods (work package P2a)
        *airflow_checks(),
    ]
    desired_info = state.get("desired")
    return {
        "ok": all(c["ok"] for c in checks),
        "expect_version": expect_version,
        "desired": desired_info,
        "checks": checks,
    }


# --------------------------------------------------------------------------- Airflow
def own_revision(app: dict[str, Any], repo_url: str) -> str | None:
    """``targetRevision`` of the sources of ``repo_url`` (one value), None if there is none."""
    revisions = {s.get("targetRevision") for s in app_sources(app) if s.get("repoURL") == repo_url}
    if len(revisions) > 1:
        raise AssertionError(f"sources of {repo_url} track different revisions: {revisions}")
    return revisions.pop() if revisions else None


def chart_parameters(app: dict[str, Any]) -> dict[str, str]:
    """Helm parameters of the chart sources of an Application (name -> value)."""
    return {
        p["name"]: str(p.get("value"))
        for s in app_sources(app)
        if s.get("chart")
        for p in (s.get("helm") or {}).get("parameters") or []
    }


def git_sync_env(pod_spec: dict[str, Any]) -> dict[str, str]:
    """Revision variables of the git-sync containers of a pod template (``name.VAR`` -> value)."""
    out: dict[str, str] = {}
    for c in [*pod_spec.get("initContainers", []), *pod_spec.get("containers", [])]:
        if "git-sync" not in c.get("name", ""):
            continue
        for e in c.get("env", []):
            if e["name"] in GIT_SYNC_REVISION_ENV and "value" in e:
                out[f"{c['name']}.{e['name']}"] = e["value"]
    return out


def image_digest(ref: str) -> str:
    """``sha256:<hex>`` of ``repo@sha256:<hex>`` or of a container runtime image ID."""
    match = re.search(r"sha256:[0-9a-f]{64}", ref or "")
    if not match:
        raise ValueError(f"no digest in {ref!r}")
    return match[0]


def pod_task_timings(pod: dict[str, Any], base: str = "base") -> dict[str, Any]:
    """Created, scheduled, base container started/finished of a pipeline pod and the gaps."""
    meta, status = pod["metadata"], pod.get("status") or {}
    labels = meta.get("labels") or {}
    created = parse_ts(meta["creationTimestamp"])
    conditions = {c["type"]: c for c in status.get("conditions", [])}
    statuses = {c["name"]: c for c in status.get("containerStatuses", [])}
    state = (statuses.get(base) or {}).get("state") or {}
    detail = state.get("running") or state.get("terminated") or {}
    started = detail.get("startedAt")
    finished = (state.get("terminated") or {}).get("finishedAt")
    container = next((c for c in pod["spec"]["containers"] if c["name"] == base), {})
    return {
        "pod": meta["name"],
        "task_id": labels.get("task_id"),
        "try_number": labels.get("try_number"),
        "phase": status.get("phase"),
        "image": container.get("image"),
        "image_id": (statuses.get(base) or {}).get("imageID"),
        "created": meta["creationTimestamp"],
        "scheduled": conditions.get("PodScheduled", {}).get("lastTransitionTime"),
        "base_started": started,
        "base_finished": finished,
        "exit_code": (state.get("terminated") or {}).get("exitCode"),
        "created_to_base_started_s": (
            round((parse_ts(started) - created).total_seconds(), 1) if started else None
        ),
        "base_run_s": (
            round((parse_ts(finished) - parse_ts(started)).total_seconds(), 1)
            if started and finished
            else None
        ),
    }


def task_instance_summary(items: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Task instances of one run (``/api/v2/.../taskInstances``) by task id."""
    return {
        ti["task_id"]: {
            "state": ti.get("state"),
            "try_number": ti.get("try_number"),
            "start_date": ti.get("start_date"),
            "end_date": ti.get("end_date"),
            "duration_s": round(ti["duration"], 2) if ti.get("duration") is not None else None,
            "operator": ti.get("operator"),
        }
        for ti in sorted(items, key=lambda t: t.get("start_date") or "")
    }


def info_problems(info: Any) -> list[str]:
    """What is wrong with the XCom of ``mlops info --json`` from a pipeline pod."""
    if not isinstance(info, dict):
        return [f"XCom is not a JSON object: {type(info).__name__}"]
    problems = []
    if not info.get("mlops_framework"):
        problems.append("no mlops_framework version")
    storage = info.get("storage") or {}
    if storage.get("kind") != "s3" or S3_IN_CLUSTER not in str(storage.get("location")):
        problems.append(f"storage {storage!r}")
    if info.get("mlflow_tracking_uri") != MLFLOW_IN_CLUSTER:
        problems.append(f"mlflow_tracking_uri {info.get('mlflow_tracking_uri')!r}")
    return problems


def dagrun_count(dag_id: str, metric: str = DAGRUN_SUCCESS_METRIC) -> float:
    """Successful runs of ``dag_id`` counted by the StatsD exporter (0 without a series)."""
    result = prom_query(f'sum({metric}{{dag_id="{dag_id}"}})')
    return float(result[0]["value"][1]) if result else 0.0


def can_i(verb_resource: Sequence[str], namespace: str, service_account: str) -> bool:
    """``kubectl auth can-i`` as a service account (yes/no)."""
    proc = kubectl(
        "auth",
        "can-i",
        *verb_resource,
        "-n",
        namespace,
        f"--as=system:serviceaccount:{service_account}",
        check=False,
    )
    answer = proc.stdout.strip().splitlines()[-1:] or [""]
    return answer[0] == "yes"


class AirflowApi:
    """The Airflow REST API on the host port with a JWT of the admin user (deploy/.env)."""

    def __init__(self, base: str = AIRFLOW_URI) -> None:
        import requests

        self.base = base
        self.session = requests.Session()
        self.token: str | None = None

    def login(self, user: str, password: str) -> Any:
        resp = self.session.post(
            f"{self.base}/auth/token", json={"username": user, "password": password}, timeout=15
        )
        if resp.status_code in (200, 201):
            self.token = resp.json()["access_token"]
        return resp

    def request(self, method: str, path: str, **kwargs: Any) -> Any:
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        resp = self.session.request(
            method, f"{self.base}{path}", headers=headers, timeout=30, **kwargs
        )
        resp.raise_for_status()
        return resp.json() if resp.content else {}

    def get(self, path: str, **kwargs: Any) -> Any:
        return self.request("GET", path, **kwargs)


def airflow_admin() -> tuple[str, str]:
    """Admin user and password of deploy/.env (never printed)."""
    env = read_env(ENV_FILE)
    missing = [k for k in ("AIRFLOW_ADMIN_USER", "AIRFLOW_ADMIN_PASSWORD") if not env.get(k)]
    if missing:
        raise AssertionError(f"{ENV_FILE.name} has no {', '.join(missing)}")
    return env["AIRFLOW_ADMIN_USER"], env["AIRFLOW_ADMIN_PASSWORD"]


def airflow_session() -> AirflowApi:
    """A logged-in API client."""
    api = AirflowApi()
    resp = api.login(*airflow_admin())
    if api.token is None:
        raise AssertionError(f"login refused: HTTP {resp.status_code}")
    return api


def expected_pipeline_image(repo_url: str, sha: str) -> str:
    """``training`` of dags/pipeline_images.json at the commit git-sync serves."""
    url = github_raw_url(repo_url, sha, "dags/pipeline_images.json")
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))["training"]


class PodWatcher(threading.Thread):
    """Polls the pods of one DAG every ``interval`` s and keeps the last state of each pod.

    Pipeline pods are deleted after success, so a run's pods are only visible while it runs.
    """

    def __init__(self, dag_id: str, interval: float = 1.0) -> None:
        super().__init__(daemon=True, name="pod-watcher")
        self.selector = f"dag_id={dag_id},kubernetes_pod_operator=True"
        self.interval = interval
        self.pods: dict[str, dict[str, Any]] = {}
        self.errors: list[str] = []
        self._stop_event = threading.Event()

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                out = kubectl("-n", CORE_NS, "get", "pods", "-l", self.selector, "-o", "json")
                for pod in json.loads(out.stdout)["items"]:
                    self.pods[pod["metadata"]["uid"]] = pod
            except Exception as exc:
                self.errors.append(str(exc)[:200])
            self._stop_event.wait(self.interval)

    def stop(self) -> list[dict[str, Any]]:
        self._stop_event.set()
        self.join(30)
        return list(self.pods.values())


def trigger_and_wait(
    api: AirflowApi, dag_id: str, limit: float, watcher: PodWatcher | None = None
) -> dict[str, Any]:
    """Unpause ``dag_id``, start one run through the REST API and wait for a final state."""
    api.request("PATCH", f"/api/v2/dags/{dag_id}", json={"is_paused": False})
    run_id = f"smoke__{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:6]}"
    if watcher is not None:
        watcher.start()
    triggered = time.perf_counter()
    run = api.request(
        "POST",
        f"/api/v2/dags/{dag_id}/dagRuns",
        json={"dag_run_id": run_id, "logical_date": None, "conf": {}},
    )

    def final() -> dict[str, Any] | None:
        body = api.get(f"/api/v2/dags/{dag_id}/dagRuns/{run_id}")
        return body if body.get("state") in ("success", "failed") else None

    try:
        body, _ = poll(final, limit, 2.0)
    finally:
        pods = watcher.stop() if watcher is not None else []
    seconds = round(time.perf_counter() - triggered, 2)
    tis = api.get(f"/api/v2/dags/{dag_id}/dagRuns/{run_id}/taskInstances")["task_instances"]
    return {
        "dag_id": dag_id,
        "run_id": run["dag_run_id"],
        "state": body["state"],
        "seconds_trigger_to_final_state": seconds,
        "start_date": body.get("start_date"),
        "end_date": body.get("end_date"),
        "run_duration_s": body.get("duration"),
        "tasks": task_instance_summary(tis),
        "pods": [pod_task_timings(p) for p in pods],
        "pod_watch_errors": watcher.errors[:5] if watcher is not None else [],
    }


def check_pod_run(
    result: dict[str, Any], image: str, info: Any, pod_tasks: Sequence[str] = POD_TASKS
) -> list[str]:
    """Problems of a smoke run: the XCom of ``mlops info`` and the image of every pod."""
    problems = info_problems(info)
    pod_images = sorted({p["image"] for p in result["pods"]})
    if pod_images != [image]:
        problems.append(f"pods ran {pod_images}, pipeline_images.json has {image}")
    digests = sorted({image_digest(p["image_id"]) for p in result["pods"] if p["image_id"]})
    if digests != [image_digest(image)]:
        problems.append(f"image IDs {digests} differ from {image_digest(image)}")
    seen = {p["task_id"] for p in result["pods"]}
    if seen != set(pod_tasks):
        problems.append(f"pods seen for {sorted(seen)}, expected {sorted(pod_tasks)}")
    return problems


def airflow_checks() -> list[dict[str, Any]]:
    """Smoke checks of Airflow on the cluster (also part of ``smoke``)."""
    import requests

    state: dict[str, Any] = {}

    def application() -> dict[str, Any]:
        app = get_app(AIRFLOW_APP)
        revision = own_revision(app, REPO_URL)
        if revision is None:
            raise AssertionError("the airflow Application reads nothing from this repository")
        sha = remote_head(REPO_URL, revision)
        if not synced_at(app, REPO_URL, sha):
            raise AssertionError(f"not Synced/Healthy at {sha[:7]}: {app_overview(app)}")
        params = chart_parameters(app)
        if {k: params.get(k) for k in GIT_SYNC_PARAMETERS} != dict.fromkeys(
            GIT_SYNC_PARAMETERS, revision
        ):
            raise AssertionError(f"git-sync parameters {params} do not follow {revision}")
        env: dict[str, str] = {}
        for name in ("airflow-scheduler", "airflow-dag-processor"):
            out = kubectl("-n", CORE_NS, "get", "deployment", name, "-o", "json").stdout
            dep = json.loads(out)
            if not deployment_settled(dep):
                raise AssertionError(f"{name} is not fully rolled out")
            found = git_sync_env(dep["spec"]["template"]["spec"])
            bad = {k: v for k, v in found.items() if v not in (revision, "HEAD")}
            if not found or bad:
                raise AssertionError(f"{name} git-sync revision {found}")
            env.update({f"{name}/{k}": v for k, v in found.items()})
        state.update(revision=revision, sha=sha)
        return {
            "application": app_overview(app),
            "target_revision": revision,
            "head_sha": sha,
            "git_sync_parameters": params,
            "git_sync_env": env,
        }

    def login() -> dict[str, Any]:
        anonymous = requests.get(f"{AIRFLOW_URI}/api/v2/dags", timeout=15)
        if anonymous.status_code not in (401, 403):
            raise AssertionError(f"unauthenticated GET /api/v2/dags: HTTP {anonymous.status_code}")
        user, password = airflow_admin()
        wrong = AirflowApi().login(user, password + "-wrong")
        if wrong.status_code in (200, 201):
            raise AssertionError("a wrong password was accepted")
        api = AirflowApi()
        resp = api.login(user, password)
        if api.token is None:
            raise AssertionError(f"admin login refused: HTTP {resp.status_code}")
        version = api.get("/api/v2/version")
        health = requests.get(f"{AIRFLOW_URI}/api/v2/monitor/health", timeout=15).json()
        state["api"] = api
        return {
            "unauthenticated_status": anonymous.status_code,
            "wrong_password_status": wrong.status_code,
            "login_status": resp.status_code,
            "version": version,
            "health": {k: (v or {}).get("status") for k, v in health.items()},
        }

    def dags() -> dict[str, Any]:
        api = state.get("api") or airflow_session()

        def listed() -> dict[str, Any] | None:
            body = api.get("/api/v2/dags", params={"limit": 100})
            ids = sorted(d["dag_id"] for d in body["dags"])
            return {"dag_ids": ids} if SMOKE_DAG in ids else None

        found, seconds = poll(listed, 300, 5)
        errors = api.get("/api/v2/importErrors")
        if errors.get("total_entries"):
            files = [e.get("filename") for e in errors["import_errors"]]
            raise AssertionError(f"import errors: {files}")
        return {**found, "import_errors": 0, "seconds_until_listed": seconds}

    def smoke_run() -> dict[str, Any]:
        api = state.get("api") or airflow_session()
        sha = state.get("sha")
        if sha is None:
            sha = remote_head(REPO_URL, own_revision(get_app(AIRFLOW_APP), REPO_URL) or "main")
        image = expected_pipeline_image(REPO_URL, sha)
        state["dagrun_count_before"] = dagrun_count(SMOKE_DAG)
        result = trigger_and_wait(api, SMOKE_DAG, SMOKE_RUN_LIMIT_S, PodWatcher(SMOKE_DAG))
        state["run"] = result
        if result["state"] != "success":
            raise AssertionError(f"run {result['run_id']} ended {result['state']}: {result}")
        run_path = f"/api/v2/dags/{SMOKE_DAG}/dagRuns/{result['run_id']}/taskInstances"
        xcom = "xcomEntries/return_value"
        info = api.get(f"{run_path}/mlops_info/{xcom}", params={"deserialize": True})["value"]
        checked = api.get(f"{run_path}/check_info/{xcom}", params={"deserialize": True})["value"]
        if isinstance(info, str):
            info = json.loads(info)
        problems = check_pod_run(result, image, info)
        if problems:
            raise AssertionError("; ".join(problems))
        overhead = [
            {
                "task_id": p["task_id"],
                "task_duration_s": result["tasks"].get(p["task_id"], {}).get("duration_s"),
                "pod_created_to_base_started_s": p["created_to_base_started_s"],
                "base_run_s": p["base_run_s"],
            }
            for p in result["pods"]
        ]
        return {
            **result,
            "expected_image": image,
            "xcom_mlops_info": info,
            "xcom_check_info": checked,
            "pod_start_overhead": overhead,
        }

    def rbac() -> dict[str, Any]:
        accounts = {
            "pipeline": f"{CORE_NS}:{PIPELINE_SA}",
            "scheduler": f"{CORE_NS}:{SCHEDULER_SA}",
        }
        answers = {}
        for key in RBAC_EXPECTED:
            who, verb, resource, namespace = key.split(" ")
            answers[key] = can_i([verb, resource], namespace, accounts[who])
        wrong = {k: v for k, v in answers.items() if v != RBAC_EXPECTED[k]}
        if wrong:
            raise AssertionError(f"unexpected permissions: {wrong}")
        return {"can_i": answers}

    def statsd() -> dict[str, Any]:
        def target() -> list[dict[str, Any]] | None:
            resp = requests.get(f"{PROMETHEUS_URI}/api/v1/targets?state=active", timeout=10)
            resp.raise_for_status()
            found = [
                t
                for t in resp.json()["data"]["activeTargets"]
                if t["labels"].get("namespace") == CORE_NS
                and t["labels"].get("service") == "airflow-statsd"
            ]
            return found if found and all(t["health"] == "up" for t in found) else None

        targets, seconds = poll(target, 240, 5)
        before = state.get("dagrun_count_before") or 0.0
        count, metric_seconds = poll(lambda: (c := dagrun_count(SMOKE_DAG)) > before and c, 180, 2)
        heartbeat = prom_query("sum(rate(airflow_scheduler_heartbeat[3m])) * 60")
        return {
            "targets": [
                {k: t["labels"].get(k) for k in ("job", "instance")} | {"health": t["health"]}
                for t in targets
            ],
            "seconds_until_target_up": seconds,
            "dagrun_metric": f'sum({DAGRUN_SUCCESS_METRIC}{{dag_id="{SMOKE_DAG}"}})',
            "dagrun_count_before_run": before,
            "dagrun_count_after_run": count,
            "seconds_polled_until_metric_counted_the_run": metric_seconds,
            "run_end_date": (state.get("run") or {}).get("end_date"),
            "metric_seen_utc": datetime.now(UTC).isoformat(),
            "scheduler_heartbeats_per_minute": [s["value"][1] for s in heartbeat],
        }

    def promotion() -> dict[str, Any]:
        proc = kubectl("-n", CORE_NS, "get", "secret", "github-app", "-o", "json", check=False)
        if proc.returncode != 0:
            return {"promotion": "promotion disabled", "secret_keys": []}
        keys = sorted((json.loads(proc.stdout).get("data") or {}).keys())  # names, no values
        return {"promotion": "enabled", "secret_keys": keys}

    return [
        check("airflow_application", application),
        check("airflow_login", login),
        check("airflow_dags", dags),
        check("airflow_smoke_run", smoke_run),
        check("airflow_pipeline_rbac", rbac),
        check("airflow_statsd", statsd),
        check("airflow_promotion", promotion),
    ]


def airflow_smoke() -> dict[str, Any]:
    """Only the Airflow checks (sub-command ``airflow``)."""
    checks = airflow_checks()
    return {"ok": all(c["ok"] for c in checks), "checks": checks}


def airflow_alert(dag_id: str, limit: float) -> dict[str, Any]:
    """Run ``dag_id`` (a DAG that always fails); seconds until AirflowDagRunFailed mails."""
    api = airflow_session()
    before = {m["ID"] for m in mailpit_messages()}
    result: dict[str, Any] = {
        "dag_id": dag_id,
        "alertname": "AirflowDagRunFailed",
        "limit_s": limit,
    }

    def listed() -> bool:
        body = api.get("/api/v2/dags", params={"limit": 100})
        return any(d["dag_id"] == dag_id for d in body["dags"])

    _, result["seconds_until_dag_listed"] = poll(listed, 300, 5)
    run = trigger_and_wait(api, dag_id, 900)
    run_done = time.perf_counter()
    result["run"] = run
    if run["state"] != "failed":
        result["ok"] = False
        result["error"] = f"the drill DAG ended {run['state']}, expected failed"
        return result
    metric = f'airflow_dagrun_failed_count{{dag_id="{dag_id}"}}'
    firing = f'ALERTS{{alertname="AirflowDagRunFailed", dag_id="{dag_id}", alertstate="firing"}}'

    def mail() -> dict[str, Any] | None:
        for m in mailpit_messages():
            if m["ID"] not in before and mail_matches(m, "AirflowDagRunFailed"):
                return m
        return None

    try:
        poll(lambda: prom_query(metric), limit, 2)
        result["seconds_run_end_to_metric"] = round(time.perf_counter() - run_done, 2)
        poll(lambda: prom_query(firing), limit, 2)
        result["seconds_run_end_to_alert_firing"] = round(time.perf_counter() - run_done, 2)
        message, _ = poll(mail, limit, 1)
        result["seconds_run_end_to_email"] = round(time.perf_counter() - run_done, 2)
        result["email"] = {
            "id": message.get("ID"),
            "created": message.get("Created"),
            "subject": message.get("Subject"),
            "from": (message.get("From") or {}).get("Address"),
            "to": [r.get("Address") for r in message.get("To") or []],
            "problems": mail_check(message, "FIRING"),
        }
        result["ok"] = not result["email"]["problems"]
    except TimeoutError as exc:
        result["ok"] = False
        result["error"] = str(exc)
    finally:
        api.request("PATCH", f"/api/v2/dags/{dag_id}", json={"is_paused": True})
    return result


def airflow_containers(containers: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Footprint of the Airflow pods (mlops-core, pod name ``airflow-*``) by pod."""
    pods: dict[str, dict[str, Any]] = {}
    for c in containers:
        if c.get("namespace") != CORE_NS or not str(c.get("pod") or "").startswith("airflow-"):
            continue
        entry = pods.setdefault(
            c["pod"], {"containers": 0, "mem_mib_mean": 0.0, "cpu_pct_mean": 0.0}
        )
        entry["containers"] += 1
        entry["mem_mib_mean"] += (c.get("mem_mib") or {}).get("mean") or 0.0
        entry["cpu_pct_mean"] += (c.get("cpu_pct") or {}).get("mean") or 0.0
    rounded = {
        pod: {
            **v,
            "mem_mib_mean": round(v["mem_mib_mean"], 1),
            "cpu_pct_mean": round(v["cpu_pct_mean"], 2),
        }
        for pod, v in sorted(pods.items())
    }
    return {
        "pods": rounded,
        "mem_mib_mean": round(sum(v["mem_mib_mean"] for v in rounded.values()), 1),
        "cpu_pct_mean": round(sum(v["cpu_pct_mean"] for v in rounded.values()), 2),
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
    result = sampler.stop()
    return {"duration_s": duration, **result, "airflow": airflow_containers(result["containers"])}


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


def mailpit_messages() -> list[dict[str, Any]]:
    """Summaries of the messages in Mailpit (newest first)."""
    import requests

    resp = requests.get(f"{MAILPIT_URI}/api/v1/messages?limit=200", timeout=10)
    resp.raise_for_status()
    return resp.json().get("messages") or []


FORWARD_LINE = re.compile(r"Forwarding from 127\.0\.0\.1:(\d+) ->")


@contextlib.contextmanager
def port_forward(namespace: str, target: str, port: int) -> Iterator[str]:
    """``kubectl port-forward`` to a free local port; yields ``http://127.0.0.1:<port>``.

    POST bodies go this way: ``kubectl create --raw`` sends them without a Content-Type, and
    Alertmanager's v2 API accepts only ``application/json`` (docs/issues/cluster.md).
    """
    cmd = [find_tool("kubectl"), "--context", CONTEXT, "-n", namespace, "port-forward"]
    cmd += ["--address", "127.0.0.1", target, f":{port}"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        assert proc.stdout is not None
        line = proc.stdout.readline()
        match = FORWARD_LINE.search(line)
        if not match:
            raise RuntimeError(f"port-forward to {target} did not start: {line.strip()!r}")
        threading.Thread(target=proc.stdout.read, daemon=True).start()  # keep the pipe drained
        yield f"http://127.0.0.1:{match[1]}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def post_alerts(base: str, alerts: list[dict[str, Any]]) -> None:
    """POST alerts to Alertmanager's v2 API (``base`` = a port-forward of its Service)."""
    import requests

    resp = requests.post(f"{base}/api/v2/alerts", json=alerts, timeout=10)
    resp.raise_for_status()


def alert_mail(limit: float) -> dict[str, Any]:
    """Post a test alert; seconds until its e-mail (and the "resolved" e-mail) is in Mailpit."""
    with port_forward(MONITORING_NS, "svc/kube-prometheus-stack-alertmanager", 9093) as base:
        return alert_mail_via(base, limit)


def alert_mail_via(alertmanager: str, limit: float) -> dict[str, Any]:
    """The drill of :func:`alert_mail` against the Alertmanager at ``alertmanager``."""
    from datetime import timedelta

    import requests

    drill_id = uuid.uuid4().hex[:12]
    alertname = f"MlopsAlertMailDrill{drill_id}"
    before = {m["ID"] for m in mailpit_messages()}
    result: dict[str, Any] = {
        "alertname": alertname,
        "drill_id": drill_id,
        "route": {"from": ALERT_FROM, "to": ALERT_TO, "smarthost": "mailpit.monitoring.svc:1025"},
        "limit_s": limit,
    }
    found: dict[str, dict[str, Any]] = {}

    def wait_mail(status: str) -> tuple[dict[str, Any], float]:
        def look() -> dict[str, Any] | None:
            for m in mailpit_messages():
                if m["ID"] in before or m["ID"] in {f["ID"] for f in found.values()}:
                    continue
                if mail_matches(m, alertname) and f"[{status}" in (m.get("Subject") or ""):
                    return m
            return None

        return poll(look, limit, 0.5)

    starts = datetime.now(UTC)
    posted = time.perf_counter()
    post_alerts(
        alertmanager, [test_alert(alertname, drill_id, starts, starts + timedelta(minutes=10))]
    )
    try:
        message, seconds = wait_mail("FIRING")
        found["firing"] = message
        result["firing"] = {
            "posted_utc": starts.isoformat(),
            "seconds_alert_to_email": round(time.perf_counter() - posted, 2),
            "poll_seconds": seconds,
            "mail_created": message.get("Created"),
            "subject": message.get("Subject"),
            "from": (message.get("From") or {}).get("Address"),
            "to": [r.get("Address") for r in message.get("To") or []],
            "problems": mail_check(message, "FIRING"),
        }
        resolved_at = datetime.now(UTC)
        resolved = time.perf_counter()
        post_alerts(alertmanager, [test_alert(alertname, drill_id, starts, resolved_at)])
        message, seconds = wait_mail("RESOLVED")
        found["resolved"] = message
        result["resolved"] = {
            "resolved_utc": resolved_at.isoformat(),
            "seconds_resolve_to_email": round(time.perf_counter() - resolved, 2),
            "mail_created": message.get("Created"),
            "subject": message.get("Subject"),
            "problems": mail_check(message, "RESOLVED"),
        }
        detail = requests.get(f"{MAILPIT_URI}/api/v1/message/{found['firing']['ID']}", timeout=10)
        detail.raise_for_status()
        result["firing"]["body_names_drill"] = drill_id in (detail.json().get("Text") or "") + (
            detail.json().get("HTML") or ""
        )
        result["ok"] = not (
            result["firing"]["problems"]
            or result["resolved"]["problems"]
            or not result["firing"]["body_names_drill"]
        )
    except TimeoutError as exc:
        result["ok"] = False
        result["error"] = f"no e-mail within {limit} s: {exc}"
    finally:
        ids = [m["ID"] for m in found.values()]
        if ids:
            requests.delete(f"{MAILPIT_URI}/api/v1/messages", json={"IDs": ids}, timeout=10)
        left = [m["ID"] for m in mailpit_messages() if m["ID"] in ids]
        result["test_messages_deleted"] = {"ids": ids, "left": left}
    return result


# --------------------------------------------------------------------------- pipeline DAG runs
#: Pipeline DAGs whose runs ``dag-run`` follows (docs/dags.md).
PIPELINE_DAGS = ("ingestion", "training", "monitoring", "promotion")
CGROUP_PODS = "/sys/fs/cgroup/kubelet.slice/kubelet-kubepods.slice"
FINAL_STATES = ("success", "failed")


def pod_cgroup_paths(pod: dict[str, Any], base: str = "base") -> dict[str, str]:
    """cgroup v2 folders (in the kind node) of a pod and of its base container."""
    uid = pod["metadata"]["uid"].replace("-", "_")
    qos = str((pod.get("status") or {}).get("qosClass") or "Burstable").lower()
    if qos == "guaranteed":
        pod_dir = f"{CGROUP_PODS}/kubelet-kubepods-pod{uid}.slice"
    else:
        pod_dir = (
            f"{CGROUP_PODS}/kubelet-kubepods-{qos}.slice/kubelet-kubepods-{qos}-pod{uid}.slice"
        )
    paths = {"pod": pod_dir}
    for status in (pod.get("status") or {}).get("containerStatuses") or []:
        cid = str(status.get("containerID") or "")
        if status.get("name") == base and cid.startswith("containerd://"):
            paths["base"] = f"{pod_dir}/cri-containerd-{cid.removeprefix('containerd://')}.scope"
    return paths


def parse_memory_peaks(text: str) -> dict[str, int]:
    """``<name> <bytes>`` lines (output of the node script of :class:`MemoryWatcher`)."""
    out: dict[str, int] = {}
    for line in text.splitlines():
        name, _, value = line.strip().partition(" ")
        if value.strip().isdigit():
            out[name] = int(value)
    return out


class MemoryWatcher(PodWatcher):
    """:class:`PodWatcher` that also reads ``memory.peak`` of every running pod and its base
    container in the node's cgroup v2 tree each poll; keeps the highest value seen.

    A pod is deleted a few seconds after success, so the last reading before its container
    ends is a lower bound of the true peak (polled every ``interval`` s).
    """

    def __init__(self, selector: str, interval: float = 1.0) -> None:
        super().__init__("x", interval)
        self.selector = selector
        self.peaks: dict[str, dict[str, int]] = {}

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                out = kubectl("-n", CORE_NS, "get", "pods", "-l", self.selector, "-o", "json")
                lines = []
                for pod in json.loads(out.stdout)["items"]:
                    self.pods[pod["metadata"]["uid"]] = pod
                    if (pod.get("status") or {}).get("phase") != "Running":
                        continue
                    for kind, path in pod_cgroup_paths(pod).items():
                        key = f"{pod['metadata']['name']}:{kind}"
                        lines.append(f'echo "{key} $(cat {path}/memory.peak 2>/dev/null)"')
                if lines:
                    proc = subprocess.run(
                        ["docker", "exec", NODE_CONTAINER, "sh", "-c", "; ".join(lines)],
                        capture_output=True,
                        text=True,
                        timeout=20,
                        check=False,
                    )
                    for key, value in parse_memory_peaks(proc.stdout).items():
                        pod_name, _, kind = key.partition(":")
                        entry = self.peaks.setdefault(pod_name, {})
                        entry[kind] = max(entry.get(kind, 0), value)
            except Exception as exc:
                self.errors.append(str(exc)[:200])
            self._stop_event.wait(self.interval)


def xcom_value(api: AirflowApi, dag_id: str, run_id: str, task_id: str, key: str) -> Any:
    """An XCom value (deserialised), or None when there is none."""
    path = (
        f"/api/v2/dags/{dag_id}/dagRuns/{urllib.parse.quote(run_id, safe='')}/taskInstances/"
        f"{task_id}/xcomEntries/{key}"
    )
    try:
        return api.get(path, params={"deserialize": "true"}).get("value")
    except Exception:
        return None


def task_log_tail(api: AirflowApi, dag_id: str, run_id: str, task_id: str, tries: int) -> str:
    """The last lines of a task's log (try ``tries``)."""
    path = (
        f"/api/v2/dags/{dag_id}/dagRuns/{urllib.parse.quote(run_id, safe='')}/taskInstances/"
        f"{task_id}/logs/{max(tries, 1)}"
    )
    try:
        body = api.get(path, params={"full_content": "true"})
    except Exception as exc:
        return f"log not readable: {exc}"[:300]
    content = body.get("content")
    if isinstance(content, list):
        content = "\n".join(
            str(c.get("event", c)) if isinstance(c, dict) else str(c) for c in content
        )
    return "\n".join(str(content or "").splitlines()[-15:])


def run_record(api: AirflowApi, dag_id: str, run_id: str) -> dict[str, Any]:
    """State, tasks, XComs (return values and keys pushed by the branch tasks) of one run."""
    quoted = urllib.parse.quote(run_id, safe="")
    body = api.get(f"/api/v2/dags/{dag_id}/dagRuns/{quoted}")
    tis = api.get(f"/api/v2/dags/{dag_id}/dagRuns/{quoted}/taskInstances")["task_instances"]
    tasks = task_instance_summary(tis)
    xcoms: dict[str, Any] = {}
    logs: dict[str, str] = {}
    for ti in tis:
        task_id = ti["task_id"]
        if ti.get("state") == "success":
            value = xcom_value(api, dag_id, run_id, task_id, "return_value")
            if value is not None:
                xcoms[task_id] = value
        if ti.get("state") == "failed":
            logs[task_id] = task_log_tail(api, dag_id, run_id, task_id, ti.get("try_number") or 1)
    return {
        "dag_id": dag_id,
        "run_id": run_id,
        "run_type": body.get("run_type"),
        "state": body.get("state"),
        "conf": body.get("conf"),
        "triggered_by": body.get("triggered_by"),
        "run_after": body.get("run_after"),
        "start_date": body.get("start_date"),
        "end_date": body.get("end_date"),
        "run_duration_s": body.get("duration"),
        "tasks": tasks,
        "xcom_return_values": xcoms,
        "failed_task_log_tails": logs,
    }


def runs_since(api: AirflowApi, dag_id: str, since: str) -> list[dict[str, Any]]:
    """Runs of ``dag_id`` whose ``run_after`` is at or after ``since`` (ISO time)."""
    body = api.get(f"/api/v2/dags/{dag_id}/dagRuns", params={"order_by": "-run_after", "limit": 20})
    return [r for r in body.get("dag_runs", []) if parse_ts(r["run_after"]) >= parse_ts(since)]


def asset_events_of(api: AirflowApi, dag_id: str, run_id: str) -> list[dict[str, Any]]:
    """Asset events that the run sent (``source_dag_id``/``source_run_id``)."""
    body = api.get(
        "/api/v2/assets/events",
        params={"source_dag_id": dag_id, "source_run_id": run_id, "limit": 50},
    )
    return [
        {k: e.get(k) for k in ("asset_id", "uri", "name", "extra", "timestamp", "created_dagruns")}
        for e in body.get("asset_events", [])
    ]


def guard_training(api: AirflowApi, run_id: str) -> str | None:
    """Fail a ``training`` run at once when it chose ``temporal_split`` (no training here)."""
    quoted = urllib.parse.quote(run_id, safe="")
    try:
        ti = api.get(f"/api/v2/dags/training/dagRuns/{quoted}/taskInstances/temporal_split")
    except Exception:
        return None
    if ti.get("state") not in (None, "skipped", "removed"):
        api.request("PATCH", f"/api/v2/dags/training/dagRuns/{quoted}", json={"state": "failed"})
        return f"temporal_split was {ti.get('state')}: run marked failed before train_lightgbm"
    return None


def dag_run(
    dag_id: str,
    conf: dict[str, Any],
    follow: Sequence[str],
    limit: float,
    *,
    memory_tasks: Sequence[str] = (),
    mail_limit: float = 0.0,
    no_training: bool = True,
) -> dict[str, Any]:
    """Start ``dag_id`` through the REST API with ``conf``; wait for it and for the runs of
    ``follow`` that start after it; record tasks, XComs, pods, memory and the alert e-mail."""
    api = airflow_session()
    for name in {dag_id, *follow}:
        api.request("PATCH", f"/api/v2/dags/{name}", json={"is_paused": False})
    before_mail = {m["ID"] for m in mailpit_messages()} if mail_limit else set()
    selector = "kubernetes_pod_operator=True,dag_id in (" + ",".join({dag_id, *follow}) + ")"
    watcher = MemoryWatcher(selector)
    watcher.start()
    run_id = f"p2b__{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:6]}"
    triggered_at = datetime.now(UTC).isoformat()
    started = time.perf_counter()
    api.request(
        "POST",
        f"/api/v2/dags/{dag_id}/dagRuns",
        json={"dag_run_id": run_id, "logical_date": None, "conf": conf},
    )
    guards: list[str] = []

    def final(dag: str, rid: str) -> dict[str, Any] | None:
        body = api.get(f"/api/v2/dags/{dag}/dagRuns/{urllib.parse.quote(rid, safe='')}")
        if dag == "training" and no_training and body.get("state") not in FINAL_STATES:
            note = guard_training(api, rid)
            if note:
                guards.append(note)
        return body if body.get("state") in FINAL_STATES else None

    result: dict[str, Any] = {"dag_id": dag_id, "conf": conf, "triggered_utc": triggered_at}
    try:
        poll(lambda: final(dag_id, run_id), limit, 2.0)
        result["seconds_trigger_to_final_state"] = round(time.perf_counter() - started, 2)
        followed: dict[str, list[str]] = {}
        for name in follow:
            deadline = time.perf_counter() + 120
            ids: list[str] = []
            while time.perf_counter() < deadline and not ids:
                ids = [r["dag_run_id"] for r in runs_since(api, name, triggered_at)]
                if not ids:
                    time.sleep(3)
            for rid in ids:
                poll(lambda rid=rid, name=name: final(name, rid), limit, 2.0)
            followed[name] = ids
    finally:
        pods = watcher.stop()
    result["run"] = run_record(api, dag_id, run_id)
    result["asset_events"] = asset_events_of(api, dag_id, run_id)
    result["followed_runs"] = {
        name: [run_record(api, name, rid) for rid in ids] for name, ids in followed.items()
    }
    result["guards"] = guards
    result["pods"] = [
        {**pod_task_timings(p), "dag_id": (p["metadata"].get("labels") or {}).get("dag_id")}
        for p in pods
    ]
    mib = 1024 * 1024
    result["memory_peak_mib"] = {
        p["pod"]: {k: round(v / mib, 1) for k, v in watcher.peaks.get(p["pod"], {}).items()}
        | {"task_id": p["task_id"], "dag_id": p["dag_id"]}
        for p in result["pods"]
        if not memory_tasks or p["task_id"] in memory_tasks
    }
    result["pod_watch_errors"] = watcher.errors[:5]
    if mail_limit and result["run"]["state"] == "failed":
        end = parse_ts(result["run"]["end_date"])

        def mail() -> dict[str, Any] | None:
            for m in mailpit_messages():
                subject = m.get("Subject") or ""
                if (
                    m["ID"] not in before_mail
                    and "AirflowDagRunFailed" in subject
                    and dag_id in subject
                ):
                    return m
            return None

        try:
            message, _ = poll(mail, mail_limit, 2)
            result["email"] = {
                "subject": message.get("Subject"),
                "created": message.get("Created"),
                "seconds_run_end_to_email": round(
                    (parse_ts(message["Created"]) - end).total_seconds(), 2
                ),
                "problems": mail_check(message, "FIRING"),
            }
        except TimeoutError as exc:
            result["email"] = {"error": str(exc)}
    return result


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
    a = sub.add_parser("alert-mail")
    a.add_argument(
        "--limit", type=float, default=ALERT_MAIL_LIMIT_S, help="fail after this many s per mail"
    )
    af = sub.add_parser("airflow", help="only the Airflow checks of smoke")
    ad = sub.add_parser("airflow-alert", help="failed-run alert of Airflow until its e-mail")
    ad.add_argument("--dag-id", default=ALERT_DRILL_DAG, help="a DAG that always fails")
    ad.add_argument("--limit", type=float, default=600.0, help="fail after this many s per step")
    dr = sub.add_parser("dag-run", help="start a pipeline DAG through the REST API and record it")
    dr.add_argument("--dag-id", required=True, choices=PIPELINE_DAGS)
    dr.add_argument("--conf", default="{}", help="JSON object of DAG parameters")
    dr.add_argument(
        "--follow",
        action="append",
        default=[],
        choices=PIPELINE_DAGS,
        help="also wait for and record the runs of this DAG that start after the trigger",
    )
    dr.add_argument("--limit", type=float, default=1800.0, help="seconds per run")
    dr.add_argument(
        "--memory-task", action="append", default=[], help="report memory peaks of these tasks"
    )
    dr.add_argument(
        "--mail-limit",
        type=float,
        default=0.0,
        help="when the run fails, wait this many s for its AirflowDagRunFailed e-mail",
    )
    for parser in (s, h, r, d, f, c, a, af, ad, dr):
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
    elif args.command == "alert-mail":
        result = alert_mail(args.limit)
    elif args.command == "airflow":
        result = airflow_smoke()
    elif args.command == "airflow-alert":
        result = airflow_alert(args.dag_id, args.limit)
    elif args.command == "dag-run":
        result = dag_run(
            args.dag_id,
            json.loads(args.conf),
            args.follow,
            args.limit,
            memory_tasks=args.memory_task,
            mail_limit=args.mail_limit,
        )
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
