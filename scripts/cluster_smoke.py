"""Smoke test and resilience checks of the kind cluster "mlops".

The model API is deployed by Argo CD (Application ``argocd/model-api``) from Git and run by an
Argo Rollouts ``Rollout`` with a HorizontalPodAutoscaler. Sub-commands (all talk to the cluster
through the published loopback ports and ``kubectl --context kind-mlops``; each writes one JSON
file with ``--out``):

``smoke``      MLflow health, S3 buckets, the served version in the registry, the Argo CD
               Application (``Synced``, ``Healthy``, synced revision = head of the tracked
               revision on GitHub), every API pod runs ``<image.repository>@<image.digest>`` of
               the values file at that revision, ``/health``, ``/ready``, ``/version`` and one
               prediction serve ``model.version`` of that file (and ``--expect-version``), time
               from pod creation to ready, Pod Security admission of ``serving`` and ``argocd``;
               then the platform: the other Applications, Prometheus (model API target up),
               Alertmanager, Grafana (login required), Pushgateway (a pushed metric reaches
               Prometheus and is deleted again), Mailpit, ``kubectl top``, the predictions-writer
               key, anonymous reads of ``tlc-mirror`` from a pod, Pod Security of ``monitoring``;
               then the release machinery: the Rollout is healthy, the autoscaler reads CPU, the
               prediction-log objects of a live and a warm-up test request are in the bucket
               (and the API pod's key cannot touch another bucket), the Argo Rollouts controller
               is a Prometheus target that is up, Pod Security of ``argo-rollouts``.
``alert-mail`` post a test alert to Alertmanager, wait for its e-mail (and the "resolved" one)
               in Mailpit, check subject, sender and recipient, delete the test messages.
``self-heal``  with ``--replicas N`` (the autoscaler's minimum): delete one API pod while a client
               sends one request every 100 ms; seconds until the Rollout is fully ready again,
               failed requests.
``rollout``    with 2 replicas: a harmless change (log level) and back, each released as a canary
               with analysis, the same client running throughout.
``canary-release``  ``--replicas 1|2|4``: a release without a Git change (a pod-template
               annotation set as an Application parameter) under constant load; timeline, the
               realised share of new pods per step, every analysis reading, seconds per step,
               failed requests, and that no old pod got a warm-up request (prediction log).
``canary-abort``  ``--kind failing|slow``: register a faulty copy of the served version with the
               harness, release it with the Application parameter ``model.version``; which reading
               failed, seconds to the abort and from the abort until only stable pods are left,
               wrong answers; then remove the parameter and the faulty version.
``autoscale``  raise the request rate until the autoscaler adds replicas, stop, and record the
               way back to one replica (replicas, CPU, request rate over time).
``gitops-drift``  change the autoscaler by hand (``kubectl patch``, maxReplicas) and measure the
               seconds until Argo CD has restored the state in Git; the same client running.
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
               totals per namespace (``argo-rollouts`` listed on its own as well).

With ``selfHeal: true`` Argo CD reverts any change made to the release outside Git, so the
drills set a TEMPORARY Helm parameter override on the Application
(``spec.source.helm.parameters``), wait until Argo CD has applied it, measure, and remove it
again at the end (also when the drill fails); the report records both. The drills also sample
the footprint while they run. The client opens a new connection for every request, so each one
is routed by the Service afresh.

Usage (repository root)::

    uv run python scripts/cluster_smoke.py smoke --expect-version 1 --out reports/cluster/smoke.json
    uv run python scripts/cluster_smoke.py self-heal --replicas 2 --out reports/cluster/heal.json
    uv run python scripts/cluster_smoke.py canary-release --replicas 2 --out reports/cluster/c.json
    uv run python scripts/cluster_smoke.py canary-abort --kind failing --out reports/cluster/a.json
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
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
ARGO_ROLLOUTS_NS = "argo-rollouts"
APP_NAME = "model-api"  # Argo CD Application = Helm release = Rollout = HPA name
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
    "argo-rollouts",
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
RELEASE_TIMEOUT_S = 1500.0  # a canary with three analysed steps takes about 8 minutes
ABORT_LIMIT_S = 900.0  # canary-abort fails if the release is not aborted by then
ROLLBACK_LIMIT_S = 300.0  # requirement PR6: from the abort to only stable pods
# Application parameter that changes only the pod template (an annotation): starts a release.
RELEASE_PARAMETER = "podAnnotations.mlops-framework/release-drill"
PREDICTIONS_BUCKET = "predictions"
PREDICTIONS_PREFIX = "green"  # configs/serving.yaml prediction_log.s3.prefix
TRACK_LABEL = "mlops-framework/track"
HASH_LABEL = "rollouts-pod-template-hash"
CONTROLLER_JOB = "argo-rollouts-metrics"  # Prometheus job of the Argo Rollouts controller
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


def rollout_settled(ro: dict[str, Any]) -> bool:
    """The Rollout's latest spec is fully released: phase ``Healthy``, the current pod template
    is the stable one, and every wanted replica is updated and ready (no old pod left)."""
    spec, status = ro.get("spec") or {}, ro.get("status") or {}
    want = spec.get("replicas", 1)
    current = status.get("currentPodHash")
    return (
        str(status.get("observedGeneration", "")) == str(ro["metadata"].get("generation", ""))
        and status.get("phase") == "Healthy"
        and bool(current)
        and current == status.get("stableRS")
        and status.get("updatedReplicas", 0) == want
        and status.get("readyReplicas", 0) == want
        and status.get("replicas", 0) == want
    )


def container_env(workload: dict[str, Any], name: str) -> str | None:
    """Value of one env variable of the first container of a Rollout (or any pod template)."""
    (c, *_) = workload["spec"]["template"]["spec"]["containers"]
    for e in c.get("env", []):
        if e["name"] == name:
            return e.get("value")
    return None


def canary_steps(ro: dict[str, Any]) -> list[dict[str, Any]]:
    """``spec.strategy.canary.steps`` of a Rollout."""
    return list(
        (((ro.get("spec") or {}).get("strategy") or {}).get("canary") or {}).get("steps") or []
    )


def step_name(step: dict[str, Any] | None) -> str:
    """Short name of a canary step: ``setWeight 25``, ``analysis model-api-warmup``, ``done``."""
    if step is None:
        return "done"
    if "setWeight" in step:
        return f"setWeight {step['setWeight']}"
    if "analysis" in step:
        names = [t.get("templateName") for t in step["analysis"].get("templates") or []]
        return "analysis " + ",".join(str(n) for n in names)
    return next(iter(step), "?")


def step_weight(steps: Sequence[dict[str, Any]], index: int | None) -> int | None:
    """Canary weight in effect at step ``index``: the last ``setWeight`` up to and including it
    (0 before the first, 100 once every step is done; None without a step index)."""
    if index is None:
        return None
    if index >= len(steps):
        return 100
    weight = 0
    for step in steps[: index + 1]:
        if "setWeight" in step:
            weight = int(step["setWeight"])
    return weight


def rollout_sample(ro: dict[str, Any], pods: Sequence[dict[str, Any]], t: float) -> dict[str, Any]:
    """One point of a release timeline: step, weight, pods of the new and the old ReplicaSet."""
    status = ro.get("status") or {}
    steps = canary_steps(ro)
    index = status.get("currentStepIndex")
    current, stable = status.get("currentPodHash"), status.get("stableRS")
    counts = {"new_pods": 0, "new_ready": 0, "old_pods": 0, "old_ready": 0, "terminating": 0}
    names: dict[str, list[str]] = {"new": [], "old": []}
    for pod in pods:
        if pod["metadata"].get("deletionTimestamp"):
            counts["terminating"] += 1
            continue
        side = "new" if pod["metadata"].get("labels", {}).get(HASH_LABEL) == current else "old"
        counts[f"{side}_pods"] += 1
        counts[f"{side}_ready"] += int(is_ready(pod))
        names[side].append(pod["metadata"]["name"])
    return {
        "t": round(t, 2),
        "phase": status.get("phase"),
        "abort": bool(status.get("abort")),
        "step_index": index,
        "step": step_name(steps[index] if index is not None and index < len(steps) else None),
        "weight": step_weight(steps, index),
        "current_hash": current,
        "stable_hash": stable,
        "replicas_wanted": (ro.get("spec") or {}).get("replicas"),
        **counts,
        "ready": counts["new_ready"] + counts["old_ready"],
        "new_pod_names": sorted(names["new"]),
        "old_pod_names": sorted(names["old"]),
    }


_SAMPLE_KEYS = (
    "phase",
    "abort",
    "step_index",
    "current_hash",
    "stable_hash",
    "replicas_wanted",
    "new_pods",
    "new_ready",
    "old_pods",
    "old_ready",
    "terminating",
)


def timeline_changes(samples: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The samples at which something other than the time changed (the first one always)."""
    out: list[dict[str, Any]] = []
    for s in samples:
        if not out or any(out[-1][k] != s[k] for k in _SAMPLE_KEYS):
            out.append(s)
    return out


def step_report(
    samples: Sequence[dict[str, Any]], steps: Sequence[dict[str, Any]], new_hash: str
) -> list[dict[str, Any]]:
    """Per ``setWeight`` step of the release of ``new_hash``: seconds from reaching the step to
    reaching the next ``setWeight`` (or the end), and the pods seen during its analysis."""
    own = [s for s in samples if s["current_hash"] == new_hash and s["step_index"] is not None]
    marks = [i for i, step in enumerate(steps) if "setWeight" in step]
    out = []
    for n, index in enumerate(marks):
        nxt = marks[n + 1] if n + 1 < len(marks) else len(steps)
        start = next((s["t"] for s in own if s["step_index"] >= index), None)
        end = next((s["t"] for s in own if s["step_index"] >= nxt), None)
        during = [s for s in own if index < s["step_index"] < nxt]
        pods = sorted({(s["new_ready"], s["old_ready"]) for s in during})
        first = during[0] if during else None
        out.append(
            {
                "weight": int(steps[index]["setWeight"]),
                "step_index": index,
                "start_s": start,
                "end_s": end,
                "seconds": round(end - start, 2) if start is not None and end is not None else None,
                "pods_at_analysis_start": (
                    {"new_ready": first["new_ready"], "old_ready": first["old_ready"]}
                    if first
                    else None
                ),
                "realised_share_new": (
                    round(first["new_ready"] / (first["new_ready"] + first["old_ready"]), 4)
                    if first and first["new_ready"] + first["old_ready"]
                    else None
                ),
                "ready_pod_pairs_seen_new_old": [list(p) for p in pods],
            }
        )
    return out


def analysis_summary(run: dict[str, Any]) -> dict[str, Any]:
    """Phase, step and every measurement of one AnalysisRun object."""
    status = run.get("status") or {}
    labels = run["metadata"].get("labels") or {}
    metrics = []
    for m in status.get("metricResults") or []:
        metrics.append(
            {
                "name": m.get("name"),
                "phase": m.get("phase"),
                "message": m.get("message"),
                "measurements": [
                    {
                        "phase": x.get("phase"),
                        "value": x.get("value"),
                        "started": x.get("startedAt"),
                        "finished": x.get("finishedAt"),
                        "message": x.get("message"),
                        "job": (x.get("metadata") or {}).get("job-name"),
                    }
                    for x in m.get("measurements") or []
                ],
            }
        )
    step = labels.get("step-index")
    return {
        "name": run["metadata"]["name"],
        "step_index": int(step) if step is not None and str(step).isdigit() else None,
        "templates": [t.get("templateName") for t in (run.get("spec") or {}).get("templates") or []]
        or None,
        "phase": status.get("phase"),
        "message": status.get("message"),
        "started": status.get("startedAt"),
        "completed": status.get("completedAt"),
        "metrics": metrics,
    }


def failed_readings(runs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every failed measurement in AnalysisRun summaries: run, step, metric, value, time."""
    out = []
    for run in runs:
        for metric in run["metrics"]:
            for x in metric["measurements"]:
                if x["phase"] in {"Failed", "Error", "Inconclusive"}:
                    out.append(
                        {
                            "run": run["name"],
                            "step_index": run["step_index"],
                            "metric": metric["name"],
                            "phase": x["phase"],
                            "value": x["value"],
                            "started": x["started"],
                            "message": x["message"],
                        }
                    )
    return out


def warmup_isolation(records: Sequence[dict[str, Any]], new_pods: set[str]) -> dict[str, Any]:
    """Prediction-log records of a release: which pods wrote warm-up and live records.

    ``ok`` when there are warm-up records and every one was written by a pod of the new
    ReplicaSet (the writer id is the pod name).
    """
    warm: dict[str, int] = {}
    live: dict[str, int] = {}
    for r in records:
        target = warm if r.get("traffic_class") == "warmup" else live
        writer = str(r.get("writer_id"))
        target[writer] = target.get(writer, 0) + 1
    outside = sorted(w for w in warm if w not in new_pods)
    return {
        "warmup_records": sum(warm.values()),
        "warmup_records_by_pod": dict(sorted(warm.items())),
        "live_records_by_pod": dict(sorted(live.items())),
        "warmup_records_on_other_pods": outside,
        "ok": bool(warm) and not outside,
    }


PREDICTION_KEY_RE = re.compile(
    r"^(?P<prefix>[^/]+)/dt=(?P<date>\d{4}-\d{2}-\d{2})/model_version=(?P<version>[^/]+)/"
    r"(?P<writer>.+)-(?P<ts>\d{8}T\d{12}Z)-(?P<seq>\d{6})\.jsonl\.gz$"
)


def parse_prediction_key(key: str) -> dict[str, str] | None:
    """Parts of a prediction-log object key (brief 3.2), or None if it does not match."""
    match = PREDICTION_KEY_RE.fullmatch(key)
    return match.groupdict() if match else None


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


def get_rollout() -> dict[str, Any]:
    """The model API Rollout object (Argo Rollouts)."""
    return json.loads(kubectl("-n", SERVING_NS, "get", "rollout", RELEASE, "-o", "json").stdout)


def get_hpa() -> dict[str, Any]:
    """The HorizontalPodAutoscaler of the model API."""
    return json.loads(kubectl("-n", SERVING_NS, "get", "hpa", RELEASE, "-o", "json").stdout)


def analysis_runs(pod_hash: str) -> list[dict[str, Any]]:
    """AnalysisRun objects of one pod-template hash of the Rollout, oldest first."""
    out = kubectl(
        "-n", SERVING_NS, "get", "analysisrun", "-l", f"{HASH_LABEL}={pod_hash}", "-o", "json"
    ).stdout
    items = json.loads(out)["items"]
    return sorted(items, key=lambda r: r["metadata"].get("creationTimestamp") or "")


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
    chart = fetch_values(source["repoURL"], sha, posixpath.join(source["path"], "values.yaml"))
    return {
        "repo_url": source["repoURL"],
        "target_revision": source["targetRevision"],
        "head_sha": sha,
        "values_file": path,
        "image": expected_image(values),
        "model_version": version,
        "model_version_source": version_source,
        "helm_parameters": params,
        "replicas": effective_replicas(chart, values, params),
    }


def effective_replicas(
    chart: dict[str, Any], values: dict[str, Any], params: dict[str, str]
) -> dict[str, Any]:
    """Replica settings Argo CD renders: the autoscaler's bounds, or the fixed replicaCount.

    Precedence as in Helm: parameter override > values file > chart default.
    """

    def pick(path: str, default: Any) -> Any:
        if path in params:
            return params[path]
        for source in (values, chart):
            node: Any = source
            for part in path.split("."):
                node = node.get(part) if isinstance(node, dict) else None
            if node is not None:
                return node
        return default

    enabled = str(pick("autoscaling.enabled", False)).lower() == "true"
    if enabled:
        return {
            "autoscaling": True,
            "min": int(pick("autoscaling.minReplicas", 1)),
            "max": int(pick("autoscaling.maxReplicas", 1)),
        }
    return {"autoscaling": False, "fixed": int(pick("replicaCount", 1))}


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


def check_rollout() -> dict[str, Any]:
    """The Rollout is fully released (Healthy, current = stable) with every pod ready."""
    ro = get_rollout()
    status = ro.get("status") or {}
    if not rollout_settled(ro):
        raise AssertionError(
            f"Rollout not settled: phase {status.get('phase')}, current "
            f"{status.get('currentPodHash')}, stable {status.get('stableRS')}, "
            f"{status.get('readyReplicas')}/{ro['spec'].get('replicas')} ready: "
            f"{status.get('message')}"
        )
    steps = canary_steps(ro)
    templates = json.loads(
        kubectl("-n", SERVING_NS, "get", "analysistemplate", "-o", "json").stdout
    )["items"]
    return {
        "phase": status.get("phase"),
        "stable_hash": status.get("stableRS"),
        "replicas": ro["spec"].get("replicas"),
        "ready": status.get("readyReplicas"),
        "steps": [step_name(s) for s in steps],
        "analysis_templates": sorted(t["metadata"]["name"] for t in templates),
        "progress_deadline_s": ro["spec"].get("progressDeadlineSeconds"),
        "progress_deadline_abort": ro["spec"].get("progressDeadlineAbort"),
    }


def check_autoscaler() -> dict[str, Any]:
    """The HorizontalPodAutoscaler targets the Rollout and reads the pods' CPU."""

    def reading() -> dict[str, Any] | None:
        hpa = get_hpa()
        cpu = [
            m["resource"]["current"]
            for m in (hpa.get("status") or {}).get("currentMetrics") or []
            if m.get("type") == "Resource" and m["resource"].get("name") == "cpu"
        ]
        conditions = {
            c["type"]: c["status"] for c in (hpa.get("status") or {}).get("conditions") or []
        }
        if cpu and "averageUtilization" in cpu[0] and conditions.get("ScalingActive") == "True":
            return {"hpa": hpa, "cpu": cpu[0], "conditions": conditions}
        return None

    found, seconds = poll(reading, 180, 5)
    hpa = found["hpa"]
    target = hpa["spec"]["scaleTargetRef"]
    if (target.get("kind"), target.get("name")) != ("Rollout", RELEASE):
        raise AssertionError(f"the autoscaler targets {target}, not Rollout/{RELEASE}")
    return {
        "target": target,
        "min_replicas": hpa["spec"].get("minReplicas"),
        "max_replicas": hpa["spec"].get("maxReplicas"),
        "target_cpu_utilization": [
            m["resource"]["target"] for m in hpa["spec"].get("metrics") or []
        ],
        "current_cpu": found["cpu"],
        "current_replicas": hpa["status"].get("currentReplicas"),
        "desired_replicas": hpa["status"].get("desiredReplicas"),
        "conditions": found["conditions"],
        "seconds_until_reading": seconds,
    }


POD_S3_SCRIPT = """
import json, os, boto3
from botocore.config import Config
from botocore.exceptions import ClientError
s3 = boto3.client("s3", endpoint_url=os.environ["PREDICTION_LOG_S3_ENDPOINT_URL"],
                  region_name=os.environ.get("PREDICTION_LOG_S3_REGION", "us-east-1"),
                  config=Config(s3={{"addressing_style": "path"}}, retries={{"max_attempts": 1}}))
out = {{}}
for name, call in (
    ("put predictions", lambda: s3.put_object(Bucket="predictions", Key={key!r}, Body=b"pod")),
    ("get predictions", lambda: s3.get_object(Bucket="predictions", Key={key!r})),
    ("put raw", lambda: s3.put_object(Bucket="raw", Key={key!r}, Body=b"x")),
    ("get raw", lambda: s3.get_object(Bucket="raw", Key="_smoke/none.txt")),
    ("list raw", lambda: s3.list_objects_v2(Bucket="raw", MaxKeys=1)),
    ("put monitoring", lambda: s3.put_object(Bucket="monitoring", Key={key!r}, Body=b"x")),
    ("list features", lambda: s3.list_objects_v2(Bucket="features", MaxKeys=1)),
):
    try:
        call()
        out[name] = "allowed"
    except ClientError as exc:
        out[name] = exc.response["Error"]["Code"]
print(json.dumps(out))
"""


def read_prediction_log(
    admin: Any, since: datetime, dates: Sequence[str]
) -> tuple[list[str], list[dict[str, Any]]]:
    """Keys and records of the prediction-log objects written since ``since`` for the pick-up
    ``dates`` (full-access key: the API's own key may not read)."""
    import gzip

    keys: list[str] = []
    records: list[dict[str, Any]] = []
    for date in dates:
        prefix = f"{PREDICTIONS_PREFIX}/dt={date}/"
        paginator = admin.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=PREDICTIONS_BUCKET, Prefix=prefix):
            for obj in page.get("Contents", []):
                if obj["LastModified"] < since:
                    continue
                keys.append(obj["Key"])
                body = admin.get_object(Bucket=PREDICTIONS_BUCKET, Key=obj["Key"])["Body"].read()
                for line in gzip.decompress(body).decode("utf-8").splitlines():
                    if line.strip():
                        records.append(json.loads(line))
    return keys, records


def check_prediction_log() -> dict[str, Any]:
    """A live and a warm-up test request end up as marked records in the bucket "predictions"
    under the key layout of brief 3.2; the API pod's key cannot touch another bucket."""
    from datetime import timedelta

    import requests

    env = read_env(ENV_FILE)
    admin = s3_client(
        env["S3_ACCESS_KEY_ID"], env["S3_SECRET_ACCESS_KEY"], env.get("S3_REGION", "us-east-1")
    )
    since = datetime.now(UTC) - timedelta(seconds=5)
    tag = uuid.uuid4().hex[:10]
    sent = {}
    for traffic in ("live", "warmup"):
        request_id = f"smoke-{traffic}-{tag}"
        resp = requests.post(
            f"{API_URI}/v1/predict",
            json={"trips": [SAMPLE_TRIP]},
            headers={"X-Request-ID": request_id, "X-Traffic-Class": traffic},
            timeout=10,
        )
        resp.raise_for_status()
        sent[request_id] = traffic
    date = SAMPLE_TRIP["pickup_datetime"][:10]

    def found() -> dict[str, Any] | None:
        keys, records = read_prediction_log(admin, since, [date])
        mine = [r for r in records if r.get("request_id") in sent]
        return {"keys": keys, "records": mine} if len(mine) == len(sent) else None

    result, seconds = poll(found, 120, 2)
    pods = {p["metadata"]["name"] for p in api_pods()}
    problems = []
    record_keys = []
    for key in result["keys"]:
        parts = parse_prediction_key(key)
        if parts is None:
            problems.append(f"key {key} does not follow the layout of brief 3.2")
        else:
            record_keys.append(parts)
    for r in result["records"]:
        if r.get("traffic_class") != sent[r["request_id"]]:
            problems.append(f"{r['request_id']} marked {r.get('traffic_class')}")
        if r.get("writer_id") not in pods:
            problems.append(f"{r['request_id']} written by {r.get('writer_id')}, not an API pod")
    pod = sorted(pods)[0]
    probe_key = f"_smoke/pod-{tag}.txt"
    exec_out = kubectl(
        "-n", SERVING_NS, "exec", pod, "--", "python", "-c", POD_S3_SCRIPT.format(key=probe_key)
    ).stdout
    access = json.loads(exec_out.strip().splitlines()[-1])
    admin.delete_object(Bucket=PREDICTIONS_BUCKET, Key=probe_key)
    expected_allowed = {"put predictions"}
    for name, outcome in access.items():
        if (outcome == "allowed") != (name in expected_allowed):
            problems.append(f"pod key: {name} -> {outcome}")
    if problems:
        raise AssertionError("; ".join(problems))
    return {
        "requests": sent,
        "seconds_until_in_bucket": seconds,
        "objects": result["keys"],
        "key_parts": record_keys,
        "records": [
            {k: r.get(k) for k in ("request_id", "traffic_class", "writer_id", "model_version")}
            for r in result["records"]
        ],
        "pod_key_access": {"pod": pod, **access},
        "probe_object_deleted": True,
    }


def check_rollouts_controller() -> dict[str, Any]:
    """The Argo Rollouts controller runs and Prometheus scrapes it (target up, rollout_info)."""
    import requests

    pods = json.loads(kubectl("-n", ARGO_ROLLOUTS_NS, "get", "pods", "-o", "json").stdout)["items"]
    if not pods or not all(is_ready(p) for p in pods):
        raise AssertionError("not every Argo Rollouts pod is ready")

    def target() -> list[dict[str, Any]] | None:
        resp = requests.get(f"{PROMETHEUS_URI}/api/v1/targets?state=active", timeout=10)
        resp.raise_for_status()
        own = [
            t
            for t in resp.json()["data"]["activeTargets"]
            if t["labels"].get("job") == CONTROLLER_JOB
            and t["labels"].get("namespace") == ARGO_ROLLOUTS_NS
        ]
        return own if own and all(t["health"] == "up" for t in own) else None

    targets, seconds = poll(target, 240, 5)
    info = prom_query(f'rollout_info{{exported_namespace="{SERVING_NS}", name="{RELEASE}"}}')
    if not info:
        raise AssertionError("Prometheus has no rollout_info series of the model API")
    return {
        "pods": [
            {"name": p["metadata"]["name"], "image": p["spec"]["containers"][0]["image"]}
            for p in pods
        ],
        "targets": [
            {"instance": t["labels"].get("instance"), "health": t["health"]} for t in targets
        ],
        "seconds_until_up": seconds,
        "rollout_info": [r["metric"] for r in info],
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
        # ---- releases of M3 (Argo Rollouts, autoscaler, prediction log in the object store)
        check("rollout", check_rollout),
        check("autoscaler", check_autoscaler),
        check("prediction_log", check_prediction_log),
        check("argo_rollouts_controller", check_rollouts_controller),
        check("pod_security_argo_rollouts", pod_security(ARGO_ROLLOUTS_NS)),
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

    def __init__(self, timeout: float = RELEASE_TIMEOUT_S) -> None:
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

    def set(self, values: dict[str, Any]) -> None:
        """Set the original parameters plus ``values`` WITHOUT waiting (a release that is
        expected to abort never becomes Healthy)."""
        merged = {**self.original, **{k: str(v) for k, v in values.items()}}
        self._send(parameter_list(merged))
        self.events.append({"set": {k: str(v) for k, v in values.items()}, "waited": False})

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
        self._send(params)

        def done() -> bool:
            summary = app_summary(get_application())
            # Synced must refer to the new parameters (a change that renders the same
            # manifests needs no sync operation, so the operation is not waited for).
            if summary["compared_parameters"] != wanted:
                return False
            if not synced_and_healthy(summary):
                return False
            ro = get_rollout()
            return rollout_settled(ro) and (check is None or check(ro))

        try:
            wait_until(done, self.timeout, poll=1.0)
        except TimeoutError as exc:
            summary = app_summary(get_application())
            raise TimeoutError(
                f"Argo CD did not apply the parameters {params} within {self.timeout} s: {summary}"
            ) from exc
        return round(time.perf_counter() - started, 2)

    @staticmethod
    def _send(params: list[dict[str, str]] | None) -> None:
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
        {"autoscaling.minReplicas": replicas}, lambda ro: ro["spec"].get("replicas") == replicas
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
    base = {"autoscaling.minReplicas": 2}
    scale_s = override.apply(base, lambda ro: ro["spec"].get("replicas") == 2)
    level_before = container_env(get_rollout(), "LOG_LEVEL") or "INFO"
    new_level = "DEBUG" if level_before != "DEBUG" else "INFO"
    sampler, client = Sampler(), Client()
    sampler.start()
    client.start()
    time.sleep(settle)

    t_up = client.now()
    upgrade_s = override.apply(
        {**base, "logLevel": new_level},
        lambda ro: container_env(ro, "LOG_LEVEL") == new_level,
    )
    t_up_done = client.now()
    time.sleep(settle)

    t_rb = client.now()
    rollback_s = override.apply(base, lambda ro: container_env(ro, "LOG_LEVEL") == level_before)
    t_rb_done = client.now()
    time.sleep(settle)
    probes = client.stop()
    footprint = sampler.stop()
    level_after = container_env(get_rollout(), "LOG_LEVEL")

    def window(a: float, b: float) -> dict[str, Any]:
        return summarise_probes([p for p in probes if a <= p.t < b])

    return {
        "replicas": 2,
        "scale_seconds": scale_s,
        "upgrade": {
            "change": f"logLevel {level_before} -> {new_level} (parameter override; canary "
            "release with analysis)",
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
    """Change the autoscaler by hand (``maxReplicas`` + ``delta``); seconds until Argo CD has
    restored the state in Git. (The replica count of the Rollout belongs to the autoscaler, so
    the manual change is made to the autoscaler's own spec.)"""
    app = get_application()
    before = app_summary(app)
    if not synced_and_healthy(before):
        raise RuntimeError(f"Application is not Synced/Healthy before the drill: {before}")
    replicas = desired_state(app)["replicas"]
    if not replicas["autoscaling"]:
        raise RuntimeError("the drill needs autoscaling.enabled in Git")
    want = int(replicas["max"])
    hpa0 = get_hpa()
    if hpa0["spec"]["maxReplicas"] != want:
        raise RuntimeError(
            f"the autoscaler does not have maxReplicas {want} of Git before the drill"
        )
    target = max(1, want + delta)
    pods_before = sorted(ready_pods())
    sampler, client = Sampler(), Client()
    sampler.start()
    client.start()
    time.sleep(settle)
    seen: dict[str, Any] = {"out_of_sync": False}
    gen0 = hpa0["metadata"]["generation"]

    t_scale = client.now()
    started = time.perf_counter()
    kubectl(
        "-n",
        SERVING_NS,
        "patch",
        "hpa",
        RELEASE,
        "--type",
        "merge",
        "-p",
        json.dumps({"spec": {"maxReplicas": target}}),
    )

    def spec_restored() -> bool:
        # The manual patch and Argo CD's revert each bump the generation by one.
        hpa = get_hpa()
        return hpa["spec"]["maxReplicas"] == want and hpa["metadata"]["generation"] >= gen0 + 2

    def settled() -> bool:
        summary = app_summary(get_application())
        if summary["sync_status"] == "OutOfSync":
            seen["out_of_sync"] = True
        if (
            not synced_and_healthy(summary)
            or summary["operation_started"] == before["operation_started"]
        ):
            return False
        return rollout_settled(get_rollout()) and get_hpa()["spec"]["maxReplicas"] == want

    result: dict[str, Any] = {
        "change": "kubectl patch hpa model-api spec.maxReplicas (by hand)",
        "max_replicas_in_git": want,
        "patched_to": target,
        "ready_pods_before": pods_before,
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
        result["error"] = f"Argo CD did not restore maxReplicas {want} within {limit} s"
    result["restored_at_s"] = round(client.now(), 3)
    time.sleep(settle)
    probes = client.stop()
    footprint = sampler.stop()
    after = app_summary(get_application())
    result.update(
        {
            "out_of_sync_observed": seen["out_of_sync"],
            "ready_pods_after": sorted(ready_pods()),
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


class RolloutWatch(threading.Thread):
    """Samples the Rollout, its pods and AnalysisRuns about once a second during a drill."""

    def __init__(self, clock: Callable[[], float], interval: float = 1.0) -> None:
        super().__init__(daemon=True, name="rollout-watch")
        self.clock = clock
        self.interval = interval
        self.samples: list[dict[str, Any]] = []
        self.runs: dict[str, dict[str, Any]] = {}  # name -> last seen AnalysisRun object
        self.pods_seen: dict[str, set[str]] = {}  # pod-template hash -> pod names
        self.errors: list[str] = []
        self._stop_event = threading.Event()

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                ro = get_rollout()
                pods = api_pods(include_terminating=True)
                self.samples.append(rollout_sample(ro, pods, self.clock()))
                for p in pods:
                    labels = p["metadata"].get("labels") or {}
                    self.pods_seen.setdefault(labels.get(HASH_LABEL, "?"), set()).add(
                        p["metadata"]["name"]
                    )
                out = kubectl("-n", SERVING_NS, "get", "analysisrun", "-o", "json").stdout
                for item in json.loads(out)["items"]:
                    self.runs[item["metadata"]["name"]] = item
            except Exception as exc:  # recorded; the drill goes on
                self.errors.append(f"{type(exc).__name__}: {exc}"[:200])
            self._stop_event.wait(self.interval)

    def stop(self) -> None:
        """Stop sampling."""
        self._stop_event.set()
        self.join(30)

    def runs_of(self, pod_hash: str) -> list[dict[str, Any]]:
        """Summaries of the AnalysisRuns of ``pod_hash`` (latest state seen), in step order."""
        own = [
            r
            for r in self.runs.values()
            if (r["metadata"].get("labels") or {}).get(HASH_LABEL) == pod_hash
        ]
        own.sort(key=lambda r: r["metadata"].get("creationTimestamp") or "")
        return [analysis_summary(r) for r in own]


def warmup_job_logs(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The JSON summary line of every warm-up Job still present (``kubectl logs``)."""
    out: dict[str, Any] = {}
    for run in runs:
        for metric in run["metrics"]:
            for x in metric["measurements"]:
                if not x.get("job"):
                    continue
                proc = kubectl("-n", SERVING_NS, "logs", f"job/{x['job']}", check=False)
                lines = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
                try:
                    out[run["name"]] = json.loads(lines[-1]) if lines else proc.stderr.strip()[:200]
                except json.JSONDecodeError:
                    out[run["name"]] = lines[-1][:300]
    return out


def admin_s3() -> Any:
    """S3 client with the full-access key of ``deploy/.env`` (host port)."""
    env = read_env(ENV_FILE)
    return s3_client(
        env["S3_ACCESS_KEY_ID"], env["S3_SECRET_ACCESS_KEY"], env.get("S3_REGION", "us-east-1")
    )


def canary_release(replicas: int, settle: float, timeout: float) -> dict[str, Any]:
    """One canary release without a Git change, under constant load, with its measurements."""
    override = ParameterOverride(timeout=timeout)
    try:
        result = _canary_release(override, replicas, settle)
    finally:
        override.restore()
    return {**result, "override": override.report()}


def _canary_release(override: ParameterOverride, replicas: int, settle: float) -> dict[str, Any]:
    base = {"autoscaling.minReplicas": replicas}
    scale_s = override.apply(base, lambda ro: ro["spec"].get("replicas") == replicas)
    before = get_rollout()
    old_hash = before["status"]["stableRS"]
    drill_id = uuid.uuid4().hex[:10]
    since = datetime.now(UTC)
    sampler, client = Sampler(), Client()
    sampler.start()
    client.start()
    time.sleep(settle)
    watch = RolloutWatch(client.now)
    watch.start()
    t_start = client.now()
    error = None
    try:
        release_s = override.apply(
            {**base, RELEASE_PARAMETER: drill_id},
            lambda ro: ro["status"].get("stableRS") != old_hash,
        )
    except TimeoutError as exc:
        release_s, error = None, str(exc)[:500]
    t_end = client.now()
    time.sleep(settle)
    watch.stop()
    probes = client.stop()
    footprint = sampler.stop()
    after = get_rollout()
    new_hash = after["status"].get("currentPodHash")
    runs = watch.runs_of(new_hash)
    time.sleep(8)  # the last prediction-log flush of the old pods (flush every 5 s)
    keys, records = read_prediction_log(admin_s3(), since, [SAMPLE_TRIP["pickup_datetime"][:10]])
    new_pods = watch.pods_seen.get(new_hash, set())
    old_pods = watch.pods_seen.get(old_hash, set())
    isolation = warmup_isolation(records, new_pods)
    isolation["old_pods"] = sorted(old_pods)
    isolation["warmup_records_on_old_pods"] = sum(
        n for pod, n in isolation["warmup_records_by_pod"].items() if pod in old_pods
    )
    isolation["objects_read"] = len(keys)
    steps = canary_steps(after)
    during = [p for p in probes if t_start <= p.t <= t_end]
    readings = [
        {
            "run": r["name"],
            "step_index": r["step_index"],
            "phase": r["phase"],
            "metrics": r["metrics"],
        }
        for r in runs
    ]
    return {
        "ok": error is None and not summarise_probes(during)["failed"] and isolation["ok"],
        "error": error,
        "min_replicas": replicas,
        "drill_id": drill_id,
        "change": f"Application parameter {RELEASE_PARAMETER}={drill_id} (pod-template annotation)",
        "scale_seconds": scale_s,
        "old_hash": old_hash,
        "new_hash": new_hash,
        "release_start_s": round(t_start, 3),
        "release_end_s": round(t_end, 3),
        "seconds_total": release_s,
        "steps": step_report(watch.samples, steps, new_hash),
        "timeline": [
            {k: v for k, v in s.items() if k not in ("new_pod_names", "old_pod_names")}
            for s in timeline_changes(watch.samples)
        ],
        "analysis_runs": readings,
        "warmup_jobs": warmup_job_logs(runs),
        "warmup_isolation": isolation,
        "client_during_release": summarise_probes(during),
        "client_total": {
            "interval_s": client.interval,
            "timeout_s": client.timeout,
            **summarise_probes(probes),
        },
        "watch_errors": watch.errors[:5],
        "footprint": footprint,
    }


def run_harness_faults(args: Sequence[str]) -> dict[str, Any]:
    """``python -m harness faults ...`` against the cluster's MLflow (NodePort), with the
    environment of the bootstrap's seed step; its JSON result."""
    boot_path = REPO_ROOT / "scripts" / "cluster_bootstrap.py"
    spec = importlib.util.spec_from_file_location("_cluster_bootstrap_env", boot_path)
    assert spec is not None
    assert spec.loader is not None
    boot = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = boot
    spec.loader.exec_module(boot)
    proc = subprocess.run(
        [sys.executable, "-m", "harness", "faults", *args],
        cwd=REPO_ROOT,
        env=boot.host_mlflow_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=900,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"harness faults {' '.join(args)} failed: {proc.stderr.strip()[-1500:]}")
    return json.loads(proc.stdout)


def canary_abort(kind: str, settle: float, limit: float, delay_ms: int) -> dict[str, Any]:
    """Release a faulty copy of the served version; the analysis must abort it."""
    want = desired_state()
    stable_version = want["model_version"]
    register_args = ["register", "--kind", kind, "--from-version", str(stable_version)]
    if kind == "slow":
        register_args += ["--delay-ms", str(delay_ms)]
    registered = run_harness_faults(register_args)
    version = int(registered["version"])
    override = ParameterOverride()
    result: dict[str, Any] = {}
    try:
        result = _canary_abort(override, kind, version, int(stable_version), settle, limit)
    finally:
        try:
            restore_s = override.restore()
            result["seconds_restore_to_healthy"] = restore_s
        finally:
            result["faulty_version_removed"] = run_harness_faults(
                ["remove", "--version", str(version)]
            )
    return {"registered": registered, **result, "override": override.report()}


def _canary_abort(
    override: ParameterOverride,
    kind: str,
    version: int,
    stable_version: int,
    settle: float,
    limit: float,
) -> dict[str, Any]:
    before = get_rollout()
    if not rollout_settled(before):
        raise RuntimeError("the Rollout is not settled before the drill")
    stable_hash = before["status"]["stableRS"]
    sampler, client = Sampler(), Client()
    sampler.start()
    client.start()
    time.sleep(settle)
    watch = RolloutWatch(client.now)
    watch.start()
    t_start = client.now()
    started = time.perf_counter()
    override.set({"model.version": version})
    result: dict[str, Any] = {
        "kind": kind,
        "faulty_version": version,
        "stable_version": stable_version,
        "stable_hash": stable_hash,
        "change": f"Application parameter model.version={version}",
        "limit_s": limit,
    }
    state: dict[str, Any] = {}

    def aborted() -> bool:
        ro = get_rollout()
        status = ro.get("status") or {}
        state["rollout"] = status
        return bool(status.get("abort")) or status.get("phase") == "Degraded"

    def only_stable() -> bool:
        pods = api_pods(include_terminating=True)
        hashes = {(p["metadata"].get("labels") or {}).get(HASH_LABEL) for p in pods}
        wanted = get_rollout()["spec"].get("replicas", 1)
        ready = [p for p in pods if is_ready(p)]
        return hashes == {stable_hash} and len(ready) == wanted

    try:
        wait_until(aborted, limit, poll=0.5)
        t_abort = client.now()
        result["seconds_start_to_abort"] = round(time.perf_counter() - started, 2)
        result["new_hash"] = state["rollout"].get("currentPodHash")
        result["rollout_at_abort"] = {
            k: state["rollout"].get(k) for k in ("phase", "abort", "message", "currentStepIndex")
        }
        abort_clock = time.perf_counter()
        result["new_pods_at_abort"] = new_pod_state(result["new_hash"])
        wait_until(only_stable, ROLLBACK_LIMIT_S * 2, poll=0.5)
        t_stable = client.now()
        result["seconds_abort_to_only_stable"] = round(time.perf_counter() - abort_clock, 2)
        result["pr6_limit_s"] = ROLLBACK_LIMIT_S
        result["pr6_met"] = result["seconds_abort_to_only_stable"] <= ROLLBACK_LIMIT_S
        result["application_at_abort"] = app_summary(get_application())
        result["alert"] = wait_alert("ModelReleaseAborted", 240)
    except TimeoutError as exc:
        t_abort = t_stable = client.now()
        result["error"] = str(exc)[:500]
    time.sleep(settle)
    watch.stop()
    probes = client.stop()
    footprint = sampler.stop()
    new_hash = result.get("new_hash") or get_rollout()["status"].get("currentPodHash")
    runs = watch.runs_of(new_hash)
    failed = failed_readings(runs)
    canary_phase = [p for p in probes if t_start <= p.t <= t_stable]
    # ready pods of the stable ReplicaSet (they count as "new" while no other hash is current)
    stable_ready = [
        s["new_ready"] if s["current_hash"] == stable_hash else s["old_ready"]
        for s in watch.samples
        if s["stable_hash"] == stable_hash and s["t"] >= t_start
    ]
    slow = [p for p in canary_phase if p.ok and p.latency_ms > 100]
    result.update(
        {
            "start_s": round(t_start, 3),
            "abort_s": round(t_abort, 3),
            "only_stable_s": round(t_stable, 3),
            "failed_readings": failed,
            "first_failed_reading": failed[0] if failed else None,
            "analysis_runs": runs,
            "warmup_jobs": warmup_job_logs(runs),
            "timeline": [
                {k: v for k, v in s.items() if k not in ("new_pod_names", "old_pod_names")}
                for s in timeline_changes(watch.samples)
            ],
            "stable_pods": {
                "hash_unchanged": all(s["stable_hash"] == stable_hash for s in watch.samples),
                "min_ready_during_drill": min(stable_ready) if stable_ready else None,
                "new_pods": sorted(watch.pods_seen.get(new_hash, set())),
            },
            "client_canary_phase": {
                **summarise_probes(canary_phase),
                "answered_wrongly": sum(1 for p in canary_phase if not p.ok),
                "answered_slower_than_100ms": len(slow),
                "served_by_faulty_version": sum(
                    1 for p in canary_phase if p.model_version == str(version)
                ),
                "served_by_stable_version": sum(
                    1 for p in canary_phase if p.model_version == str(stable_version)
                ),
            },
            "client_total": {
                "interval_s": client.interval,
                "timeout_s": client.timeout,
                **summarise_probes(probes),
            },
            "watch_errors": watch.errors[:5],
            "footprint": footprint,
        }
    )
    result["ok"] = (
        "error" not in result
        and bool(failed)
        and result.get("pr6_met") is True
        and result["stable_pods"]["hash_unchanged"]
        and (result["stable_pods"]["min_ready_during_drill"] or 0) >= 1
    )
    return result


def new_pod_state(pod_hash: str | None) -> list[dict[str, Any]]:
    """Ready state and the last log lines of the pods of ``pod_hash`` (diagnosis of an abort)."""
    out = []
    for p in api_pods(include_terminating=True):
        if (p["metadata"].get("labels") or {}).get(HASH_LABEL) != pod_hash:
            continue
        name = p["metadata"]["name"]
        logs = kubectl("-n", SERVING_NS, "logs", name, "--tail", "8", check=False).stdout
        out.append(
            {
                "pod": name,
                "ready": is_ready(p),
                "restarts": sum(
                    c.get("restartCount", 0)
                    for c in (p.get("status") or {}).get("containerStatuses") or []
                ),
                "log_tail": [ln[:400] for ln in logs.splitlines()],
            }
        )
    return out


def wait_alert(alertname: str, timeout: float) -> dict[str, Any]:
    """Seconds until Prometheus has ``alertname`` firing (or the time-out, recorded)."""

    def firing() -> list[dict[str, Any]] | None:
        found = prom_query(f'ALERTS{{alertname="{alertname}", alertstate="firing"}}')
        return found or None

    try:
        found, seconds = poll(firing, timeout, 5)
        return {
            "alertname": alertname,
            "firing": True,
            "seconds": seconds,
            "labels": [r["metric"] for r in found],
        }
    except TimeoutError:
        return {"alertname": alertname, "firing": False, "seconds": None, "timeout_s": timeout}


class LoadGen:
    """``threads`` workers, each sending one prediction request after the other (a new
    connection each, ``batch`` trips per request); the count of answers per second."""

    def __init__(self, batch: int, timeout: float = 10.0) -> None:
        self.batch = batch
        self.timeout = timeout
        self.ok = 0
        self.failed = 0
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._threads: list[threading.Thread] = []

    @property
    def size(self) -> int:
        """Number of running workers."""
        return len(self._threads)

    def add(self, n: int) -> None:
        """Start ``n`` more workers."""
        for _ in range(n):
            thread = threading.Thread(target=self._work, daemon=True)
            thread.start()
            self._threads.append(thread)

    def counts(self) -> tuple[int, int]:
        """(ok, failed) so far."""
        with self._lock:
            return self.ok, self.failed

    def stop(self) -> None:
        """Stop every worker."""
        self._stop_event.set()
        for thread in self._threads:
            thread.join(self.timeout + 5)

    def _work(self) -> None:
        import requests

        body = {"trips": [SAMPLE_TRIP] * self.batch}
        while not self._stop_event.is_set():
            try:
                resp = requests.post(f"{API_URI}/v1/predict", json=body, timeout=self.timeout)
                good = resp.status_code == 200
            except Exception:
                good = False
            with self._lock:
                if good:
                    self.ok += 1
                else:
                    self.failed += 1


def autoscale_sample(hpa: dict[str, Any], ro: dict[str, Any]) -> dict[str, Any]:
    """Replicas and CPU of the autoscaler and the Rollout at one moment."""
    status = hpa.get("status") or {}
    cpu = next(
        (
            m["resource"]["current"].get("averageUtilization")
            for m in status.get("currentMetrics") or []
            if m.get("type") == "Resource" and m["resource"].get("name") == "cpu"
        ),
        None,
    )
    return {
        "hpa_current_replicas": status.get("currentReplicas"),
        "hpa_desired_replicas": status.get("desiredReplicas"),
        "cpu_utilization_pct": cpu,
        "rollout_replicas": (ro.get("spec") or {}).get("replicas"),
        "ready_pods": (ro.get("status") or {}).get("readyReplicas"),
    }


def autoscale(
    batch: int, step_threads: int, max_threads: int, step_s: float, hold_s: float, limit: float
) -> dict[str, Any]:
    """Raise the load until the autoscaler adds replicas, hold, stop, and wait for one replica."""

    # earlier load (drills, releases) may have left the autoscaler above its minimum: wait for
    # its scale-down (default stabilisation window 300 s) instead of starting from there
    def at_minimum() -> dict[str, Any] | None:
        hpa = get_hpa()
        current = (hpa.get("status") or {}).get("currentReplicas")
        ready = (get_rollout().get("status") or {}).get("readyReplicas")
        return hpa if current == hpa["spec"]["minReplicas"] == ready else None

    before, waited_for_minimum_s = poll(at_minimum, 900, 10)
    min_replicas = before["spec"]["minReplicas"]
    sampler = Sampler()
    sampler.start()
    load = LoadGen(batch)
    t0 = time.perf_counter()
    samples: list[dict[str, Any]] = []
    last = {"t": 0.0, "ok": 0}
    phase = {"name": "ramp", "scaled_up_at": None, "stopped_at": None, "back_at": None}

    def sample() -> dict[str, Any]:
        now = time.perf_counter() - t0
        ok, failed = load.counts()
        rate = (ok - last["ok"]) / (now - last["t"]) if now > last["t"] else None
        last.update({"t": now, "ok": ok})
        s = {
            "t": round(now, 1),
            "phase": phase["name"],
            "threads": load.size if phase["name"] != "cool-down" else 0,
            "answers_per_s": round(rate, 2) if rate is not None else None,
            "ok_total": ok,
            "failed_total": failed,
            **autoscale_sample(get_hpa(), get_rollout()),
        }
        samples.append(s)
        log(
            f"{s['t']:7.1f}s {s['phase']:9} threads={s['threads']:2} "
            f"rps={s['answers_per_s']} cpu={s['cpu_utilization_pct']} "
            f"hpa={s['hpa_current_replicas']}->{s['hpa_desired_replicas']} ready={s['ready_pods']}"
        )
        return s

    error = None
    try:
        load.add(step_threads)
        next_step = step_s
        while True:
            s = sample()
            now = s["t"]
            if phase["name"] == "ramp":
                if (s["hpa_desired_replicas"] or 0) > min_replicas:
                    phase.update(name="hold", scaled_up_at=now)
                elif now >= next_step:
                    if load.size >= max_threads:
                        raise TimeoutError(f"no scale-up with {load.size} threads")
                    load.add(step_threads)
                    next_step = now + step_s
            elif phase["name"] == "hold" and now - phase["scaled_up_at"] >= hold_s:
                load.stop()
                phase.update(name="cool-down", stopped_at=now)
            elif (
                phase["name"] == "cool-down"
                and s["hpa_current_replicas"] == min_replicas
                and s["ready_pods"] == min_replicas
            ):
                phase["back_at"] = now
                break
            if now > limit:
                raise TimeoutError(f"drill limit {limit} s reached in phase {phase['name']}")
            time.sleep(5)
    except TimeoutError as exc:
        error = str(exc)
    finally:
        load.stop()
        footprint = sampler.stop()
    ups = [s for s in samples if s["hpa_desired_replicas"]]
    prom_rate = prom_query(
        f'sum(rate(model_api_http_requests_total{{namespace="{SERVING_NS}", '
        f'endpoint="/v1/predict"}}[1m]))'
    )
    return {
        "ok": error is None,
        "error": error,
        "batch_trips_per_request": batch,
        "threads_per_step": step_threads,
        "step_s": step_s,
        "hold_s": hold_s,
        "waited_for_minimum_s": waited_for_minimum_s,
        "min_replicas": min_replicas,
        "max_replicas": before["spec"]["maxReplicas"],
        "target_cpu": [m["resource"]["target"] for m in before["spec"].get("metrics") or []],
        "threads_at_scale_up": next(
            (s["threads"] for s in samples if s["t"] == phase["scaled_up_at"]), None
        ),
        "seconds_load_start_to_scale_up_decision": phase["scaled_up_at"],
        "max_desired_replicas": max((s["hpa_desired_replicas"] for s in ups), default=None),
        "max_ready_pods": max((s["ready_pods"] or 0 for s in samples), default=None),
        "load_stopped_at_s": phase["stopped_at"],
        "back_to_min_at_s": phase["back_at"],
        "seconds_load_stop_to_min": (
            round(phase["back_at"] - phase["stopped_at"], 1)
            if phase["back_at"] is not None and phase["stopped_at"] is not None
            else None
        ),
        "samples": samples,
        "prometheus_request_rate_at_end": [r["value"][1] for r in prom_rate],
        "footprint": footprint,
    }


def footprint(duration: float, interval: float) -> dict[str, Any]:
    """Sample the footprint for ``duration`` seconds without load."""
    sampler = Sampler(interval)
    sampler.start()
    time.sleep(duration)
    result = sampler.stop()
    result["argo_rollouts"] = {
        "namespace": result["namespaces"].get(ARGO_ROLLOUTS_NS),
        "containers": [c for c in result["containers"] if c["namespace"] == ARGO_ROLLOUTS_NS],
    }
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
    d.add_argument("--delta", type=int, default=2, help="added to the autoscaler's maxReplicas")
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
    cr = sub.add_parser("canary-release")
    cr.add_argument(
        "--replicas",
        type=int,
        choices=(1, 2, 4),
        default=1,
        help="minimum of the autoscaler during the drill",
    )
    cr.add_argument("--settle", type=float, default=10.0)
    cr.add_argument("--timeout", type=float, default=RELEASE_TIMEOUT_S)
    ca = sub.add_parser("canary-abort")
    ca.add_argument("--kind", choices=("failing", "slow"), required=True)
    ca.add_argument("--delay-ms", type=int, default=300, help="wait of a slow version")
    ca.add_argument("--limit", type=float, default=ABORT_LIMIT_S, help="fail after this many s")
    ca.add_argument("--settle", type=float, default=10.0)
    au = sub.add_parser("autoscale")
    au.add_argument("--batch", type=int, default=20, help="trips per request")
    au.add_argument("--step-threads", type=int, default=2, help="workers added per step")
    au.add_argument("--max-threads", type=int, default=24)
    au.add_argument("--step-s", type=float, default=45.0, help="seconds between two steps")
    au.add_argument("--hold-s", type=float, default=120.0, help="load kept after the scale-up")
    au.add_argument("--limit", type=float, default=1800.0, help="fail after this many s")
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
    for parser in (s, h, r, d, f, c, a, cr, ca, au, af, ad, dr):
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
    elif args.command == "canary-release":
        result = canary_release(args.replicas, args.settle, args.timeout)
    elif args.command == "canary-abort":
        result = canary_abort(args.kind, args.settle, args.limit, args.delay_ms)
    elif args.command == "autoscale":
        result = autoscale(
            args.batch, args.step_threads, args.max_threads, args.step_s, args.hold_s, args.limit
        )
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
