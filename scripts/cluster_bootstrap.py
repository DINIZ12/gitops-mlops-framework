"""Rebuild the local kind cluster "mlops" from nothing, or delete it.

The model API and the monitoring platform are deployed by Argo CD from Git (the Applications in
deploy/argocd/apps), not by this script. Steps (each one is timed; the report goes to
``reports/cluster/bootstrap-<UTC>.json``):

1. ``preflight``   -- docker, kind, kubectl, helm and git are found; ``deploy/.env`` exists (it
   is copied from ``deploy/.env.example`` on the first run).
2. ``cluster``     -- ``kind create cluster --config deploy/kind/cluster.yaml`` unless the
   cluster exists. The current kubectl context is restored afterwards; every command here
   passes ``--context kind-mlops`` explicitly.
3. ``images``      -- build ``mlops-mlflow:kind-<sha>`` (docker/mlflow) and ``kind load`` it
   (skipped when the node already has the same image id). The model API image is NOT built
   here: the pod pulls the released image from GHCR by digest.
4. ``secrets``     -- namespaces, then the Secrets from ``deploy/.env``: ``postgres-credentials``,
   ``s3-credentials`` and ``seaweedfs-s3-config`` (the identity file of the object store) in
   mlops-core, ``predictions-writer`` in serving, ``grafana-admin`` in monitoring, and for
   Airflow in mlops-core ``airflow-metadata`` (connection URI built here with escaping),
   ``airflow-fernet-key``, ``airflow-api-secret-key``, ``airflow-jwt-secret``,
   ``airflow-admin``; ``github-app`` only when the optional GitHub App keys are set (otherwise
   an old one is deleted and the report says "disabled"). A missing key stops the step with a
   message that names every missing key.
5. ``core``        -- ``kubectl apply -k`` on a temporary overlay of ``deploy/core`` that sets the
   mlflow image tag and stamps the sha256 of the identity file on the SeaweedFS pod template;
   wait for PostgreSQL, SeaweedFS, the bucket job, the Airflow database job and MLflow.
6. ``seed``        -- on the host, against the cluster's stores through the NodePorts (object
   store ``127.0.0.1:18333``, MLflow ``127.0.0.1:15000``; the local data/ folder is neither
   read nor written): every month 2023-09..2023-12 without a feature table in the cluster is
   ingested from the local TLC mirror (``--mirror`` or ``TLC_MIRROR``; DVC pushes to
   ``dvc-store``), validated and turned into a feature table. Then, unless the registry already
   has ``@champion``, ``mlops training run --batch 2023-12`` and ``mlops registry
   bootstrap-champion --version <registered version>`` (which publishes the reference data to
   the bucket ``reference``). With an existing champion only ``mlops monitoring
   publish-reference --version <champion>`` runs (it writes nothing when the data are there).
   ``--skip-train`` never trains.
7. ``argocd``      -- ``helm upgrade --install argocd`` (chart ARGOCD_CHART_VERSION, values
   deploy/argocd/values.yaml); wait until every Argo CD workload and the web UI are ready.
8. ``platform-apps`` -- apply the Applications metrics-server, kube-prometheus-stack,
   pushgateway, airflow, mailpit, monitoring-config and argo-rollouts in this order, each with
   ``targetRevision: <--revision>`` for every source in this repository (for airflow also the
   git-sync revision); wait until each is ``Synced`` and ``Healthy`` at the head commit of that
   revision before the next one (argo-rollouts installs the Rollout CRDs that the model API
   chart needs).
9. ``application`` -- read the values file at ``--revision`` from GitHub; its ``model.version``
   must exist in the registry (not being ``@champion`` is a warning); apply the Application
   with ``targetRevision: <--revision>``, request a refresh, wait until it is ``Synced`` and
   ``Healthy`` at the head commit of that revision and the Rollout is fully released.
10. ``smoke``      -- ``scripts/cluster_smoke.py smoke --expect-version <n>``.

Usage (repository root)::

    uv run python scripts/cluster_bootstrap.py --mirror ../tlc-mirror  # full rebuild, re-runnable
    uv run python scripts/cluster_bootstrap.py --revision feat/x  # test a pushed branch
    uv run python scripts/cluster_bootstrap.py --skip-train     # never train (registry seeded)
    uv run python scripts/cluster_bootstrap.py --destroy        # delete the cluster
"""

from __future__ import annotations

import argparse
import base64
import binascii
import copy
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY = REPO_ROOT / "deploy"
KIND_CONFIG = DEPLOY / "kind" / "cluster.yaml"
CORE_DIR = DEPLOY / "core"
ARGOCD_DIR = DEPLOY / "argocd"
ARGOCD_VALUES = ARGOCD_DIR / "values.yaml"
APPS_DIR = ARGOCD_DIR / "apps"
APPLICATION_FILE = APPS_DIR / "model-api.yaml"
ENV_FILE = DEPLOY / ".env"
ENV_EXAMPLE = DEPLOY / ".env.example"
REPORT_DIR = REPO_ROOT / "reports" / "cluster"
SMOKE_SCRIPT = REPO_ROOT / "scripts" / "cluster_smoke.py"

CLUSTER = "mlops"
CONTEXT = f"kind-{CLUSTER}"
NODE_CONTAINER = f"{CLUSTER}-control-plane"
CORE_NS = "mlops-core"
SERVING_NS = "serving"
MONITORING_NS = "monitoring"
ARGOCD_NS = "argocd"
APP_NAME = "model-api"
MLFLOW_HOST_URI = "http://127.0.0.1:15000"
ARGOCD_HOST_URI = "http://127.0.0.1:18080"
OBJECT_STORE_HOST_URI = "http://127.0.0.1:18333"
# Seed of the cluster stores (brief 3.8): the training window and validation month of the
# first champion (batch 2023-12). Each month is checked separately; a month with a feature
# table in the cluster is left alone.
SEED_MONTHS = ("2023-09", "2023-10", "2023-11", "2023-12")
MIRROR_ENV = "TLC_MIRROR"
AIRFLOW_HOST_URI = "http://127.0.0.1:18081"
MODEL_NAME = "nyc-green-duration"
CHAMPION_ALIAS = "champion"
MLFLOW_IMAGE = "mlops-mlflow"

# Argo CD: the one place of the chart version (tests/deploy keeps every mention equal).
ARGOCD_RELEASE = "argocd"
ARGOCD_CHART = "oci://ghcr.io/argoproj/argo-helm/argo-cd"
ARGOCD_CHART_VERSION = "10.20.2"
DEFAULT_REVISION = "main"
APPLICATION_TIMEOUT_S = 900  # GHCR pull + model download (startup probe allows 5 min)

# This repository: every Application source with this URL follows --revision.
REPO_URL = "https://github.com/DINIZ12/gitops-mlops-framework.git"
# Applied in this order before the model API (its ServiceMonitor needs the CRD of
# kube-prometheus-stack; the rules of monitoring-config need it too; its Rollout and
# AnalysisTemplates need the CRDs of argo-rollouts). No app-of-apps.
PLATFORM_APPS = (
    "metrics-server",
    "kube-prometheus-stack",
    "pushgateway",
    "airflow",
    "mailpit",
    "monitoring-config",
    "argo-rollouts",
)
# Helm parameters of chart sources that follow --revision too: git-sync of the airflow
# Application reads the DAG files at the same revision as the Application (v4 takes the
# deprecated "branch" over "ref", so both are set).
REVISION_PARAMETERS = ("dags.gitSync.ref", "dags.gitSync.branch")
PLATFORM_APP_TIMEOUT_S = 900  # first pulls of the Prometheus, Grafana and operator images

# BuildKit adds a provenance attestation with build timestamps by default, so every build,
# even a full cache hit, gets a new image id and would be loaded into the node again.
NO_ATTESTATIONS = ("--provenance=false", "--sbom=false")

# Secrets of namespace mlops-core whose keys are the deploy/.env keys themselves.
SECRET_KEYS: dict[str, tuple[str, ...]] = {
    "postgres-credentials": (
        "POSTGRES_SUPERUSER",
        "POSTGRES_SUPERUSER_PASSWORD",
        "MLFLOW_DB_NAME",
        "MLFLOW_DB_USER",
        "MLFLOW_DB_PASSWORD",
        "AIRFLOW_DB_PASSWORD",  # role "airflow" (Job airflow-db-init)
    ),
    "s3-credentials": ("S3_ACCESS_KEY_ID", "S3_SECRET_ACCESS_KEY", "S3_REGION"),
}
# Secrets in other namespaces: (namespace, name) -> {key in the Secret: key in deploy/.env}.
MAPPED_SECRETS: dict[tuple[str, str], dict[str, str]] = {
    # The model API's object-store key: write and list in bucket "predictions" only. Keys
    # named for envFrom / secretKeyRef as the AWS SDK variables.
    (SERVING_NS, "predictions-writer"): {
        "AWS_ACCESS_KEY_ID": "PREDICTIONS_WRITER_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY": "PREDICTIONS_WRITER_SECRET_ACCESS_KEY",
        "AWS_DEFAULT_REGION": "S3_REGION",
    },
    # Grafana admin login (kube-prometheus-stack values: grafana.admin.existingSecret).
    (MONITORING_NS, "grafana-admin"): {
        "admin-user": "GRAFANA_ADMIN_USER",
        "admin-password": "GRAFANA_ADMIN_PASSWORD",
    },
    # Airflow (deploy/kind/airflow-values.yaml): key names as the chart expects them.
    (CORE_NS, "airflow-fernet-key"): {"fernet-key": "AIRFLOW_FERNET_KEY"},
    (CORE_NS, "airflow-api-secret-key"): {"api-secret-key": "AIRFLOW_API_SECRET_KEY"},
    (CORE_NS, "airflow-jwt-secret"): {"jwt-secret": "AIRFLOW_JWT_SECRET"},
    (CORE_NS, "airflow-admin"): {
        "username": "AIRFLOW_ADMIN_USER",
        "password": "AIRFLOW_ADMIN_PASSWORD",
    },
}
# Airflow's metadata database: the connection URI is built here (password escaped), never in a
# manifest (brief D25). Database and role are created by deploy/core (Job airflow-db-init).
AIRFLOW_METADATA_SECRET = "airflow-metadata"
AIRFLOW_DB_NAME = "airflow"
AIRFLOW_DB_USER = "airflow"
AIRFLOW_DB_HOST = f"postgres.{CORE_NS}.svc.cluster.local"
AIRFLOW_DB_PORT = 5432
# GitHub App (brief D22), optional: both keys or neither. The Secret holds the client id, the
# key file path in the pod and the key itself (dags/mlops_pod.py mounts it at that path).
GITHUB_APP_ENV_KEYS = ("GITHUB_APP_CLIENT_ID", "GITHUB_APP_PRIVATE_KEY_FILE")
GITHUB_APP_SECRET = "github-app"
GITHUB_APP_KEY_PATH = "/var/run/secrets/mlops/github-app/private-key.pem"
GITHUB_APP_KEYS = ("client-id", "private-key-file", "private-key.pem")
# The identity file of the SeaweedFS S3 gateway (mounted by deploy/core/mlops-core/seaweedfs.yaml).
S3_CONFIG_SECRET = "seaweedfs-s3-config"
S3_CONFIG_KEY = "s3.json"
S3_CONFIG_ANNOTATION = "mlops-framework/s3-config-sha256"
PREDICTIONS_BUCKET = "predictions"
MIRROR_BUCKET = "tlc-mirror"
REQUIRED_ENV_KEYS: tuple[str, ...] = tuple(
    dict.fromkeys(
        [k for keys in SECRET_KEYS.values() for k in keys]
        + [k for mapping in MAPPED_SECRETS.values() for k in mapping.values()]
    )
)

ADMIN_PASSWORD_HINT = (
    f"kubectl --context {CONTEXT} -n {ARGOCD_NS} get secret argocd-initial-admin-secret "
    '-o jsonpath="{.data.password}"   (base64; decode it, user "admin")'
)


class StepError(RuntimeError):
    """A bootstrap step failed; the message says why."""


# --------------------------------------------------------------------------- pure helpers
def read_env_file(path: Path) -> dict[str, str]:
    """``KEY=VALUE`` lines of a dotenv file (comments and blank lines ignored)."""
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def airflow_metadata_uri(env: dict[str, str]) -> str:
    """SQLAlchemy URI of Airflow's metadata database with user and password percent-encoded.

    Every character outside ``A-Z a-z 0-9 - . _ ~`` is escaped, so ``@ : / % # ? $`` and quotes
    in the password survive the URI parser and Airflow's ``$VAR`` expansion of the value.
    """
    user = urllib.parse.quote(AIRFLOW_DB_USER, safe="")
    password = urllib.parse.quote(env["AIRFLOW_DB_PASSWORD"], safe="")
    database = urllib.parse.quote(AIRFLOW_DB_NAME, safe="")
    return (
        f"postgresql://{user}:{password}@{AIRFLOW_DB_HOST}:{AIRFLOW_DB_PORT}/{database}"
        "?sslmode=disable"
    )


def check_fernet_key(value: str) -> None:
    """A Fernet key is 32 bytes in URL-safe base64; the message never shows the value."""
    try:
        raw = base64.urlsafe_b64decode(value.encode("ascii"))
    except (binascii.Error, UnicodeEncodeError, ValueError):
        raw = b""
    if len(raw) != 32:
        raise StepError(
            f"{ENV_FILE.name}: AIRFLOW_FERNET_KEY is not a Fernet key (32 bytes, URL-safe "
            'base64; e.g. python -c "import base64, os; '
            'print(base64.urlsafe_b64encode(os.urandom(32)).decode())")'
        )


def github_app_secret(
    env: dict[str, str], base: Path = REPO_ROOT, namespace: str = CORE_NS
) -> tuple[dict[str, Any] | None, str]:
    """The Secret ``github-app`` when both optional keys are set, else ``(None, reason)``.

    The key file is read here and goes only into the Secret; no message contains its content.
    """
    given = [k for k in GITHUB_APP_ENV_KEYS if env.get(k)]
    if not given:
        return None, f"disabled ({' and '.join(GITHUB_APP_ENV_KEYS)} not set)"
    if len(given) != len(GITHUB_APP_ENV_KEYS):
        missing = [k for k in GITHUB_APP_ENV_KEYS if k not in given]
        raise StepError(
            f"{ENV_FILE.name}: {', '.join(GITHUB_APP_ENV_KEYS)} go together; "
            f"missing values for {', '.join(missing)}"
        )
    path = Path(env["GITHUB_APP_PRIVATE_KEY_FILE"]).expanduser()
    if not path.is_absolute():
        path = base / path
    if not path.is_file():
        raise StepError(f"{ENV_FILE.name}: GITHUB_APP_PRIVATE_KEY_FILE names no file: {path}")
    pem = path.read_text(encoding="ascii", errors="replace")
    if "-----BEGIN" not in pem or "PRIVATE KEY-----" not in pem:
        raise StepError(f"{ENV_FILE.name}: GITHUB_APP_PRIVATE_KEY_FILE is not a PEM private key")
    data = {
        "client-id": env["GITHUB_APP_CLIENT_ID"],
        "private-key-file": GITHUB_APP_KEY_PATH,
        "private-key.pem": pem,
    }
    return secret_manifest(GITHUB_APP_SECRET, namespace, data), "enabled"


def missing_env_keys(env: dict[str, str]) -> list[str]:
    """Required ``deploy/.env`` keys that are absent or empty, in a stable order."""
    return [k for k in REQUIRED_ENV_KEYS if not env.get(k)]


def secret_manifest(name: str, namespace: str, data: dict[str, str]) -> dict[str, Any]:
    """An Opaque Secret with ``stringData``."""
    return {
        "apiVersion": "v1",
        "kind": "Secret",
        "type": "Opaque",
        "metadata": {
            "name": name,
            "namespace": namespace,
            "labels": {"app.kubernetes.io/part-of": "mlops-framework"},
        },
        "stringData": data,
    }


def seaweedfs_identities(env: dict[str, str]) -> str:
    """``s3.json`` of the S3 gateway: the predictions writer and anonymous mirror reads.

    The full-access identity is not in the file: SeaweedFS adds it from the
    ``AWS_ACCESS_KEY_ID`` / ``AWS_SECRET_ACCESS_KEY`` of the Secret ``s3-credentials``.
    """
    if env["PREDICTIONS_WRITER_ACCESS_KEY_ID"] == env["S3_ACCESS_KEY_ID"]:
        raise StepError(
            f"{ENV_FILE.name}: PREDICTIONS_WRITER_ACCESS_KEY_ID must differ from S3_ACCESS_KEY_ID"
        )
    config = {
        "identities": [
            {
                "name": "predictions-writer",
                "credentials": [
                    {
                        "accessKey": env["PREDICTIONS_WRITER_ACCESS_KEY_ID"],
                        "secretKey": env["PREDICTIONS_WRITER_SECRET_ACCESS_KEY"],
                    }
                ],
                "actions": [f"Write:{PREDICTIONS_BUCKET}", f"List:{PREDICTIONS_BUCKET}"],
            },
            {
                "name": "anonymous",
                "actions": [f"Read:{MIRROR_BUCKET}", f"List:{MIRROR_BUCKET}"],
            },
        ]
    }
    return json.dumps(config, indent=2) + "\n"


def s3_config_sha256(env: dict[str, str]) -> str:
    """sha256 of the identity file (stamped on the SeaweedFS pod template)."""
    return hashlib.sha256(seaweedfs_identities(env).encode("utf-8")).hexdigest()


def build_secrets(env: dict[str, str], namespace: str = CORE_NS) -> list[dict[str, Any]]:
    """Every Secret the cluster needs, from the env-file values.

    Raises :class:`StepError` naming all missing keys at once.
    """
    missing = missing_env_keys(env)
    if missing:
        raise StepError(
            f"{ENV_FILE.name}: missing values for {', '.join(missing)} "
            f"(add them; template {ENV_EXAMPLE.name})"
        )
    secrets = [
        secret_manifest(name, namespace, {k: env[k] for k in keys})
        for name, keys in SECRET_KEYS.items()
    ]
    secrets.append(
        secret_manifest(S3_CONFIG_SECRET, namespace, {S3_CONFIG_KEY: seaweedfs_identities(env)})
    )
    for (ns, name), mapping in MAPPED_SECRETS.items():
        secrets.append(secret_manifest(name, ns, {key: env[src] for key, src in mapping.items()}))
    check_fernet_key(env["AIRFLOW_FERNET_KEY"])
    secrets.append(
        secret_manifest(
            AIRFLOW_METADATA_SECRET, namespace, {"connection": airflow_metadata_uri(env)}
        )
    )
    return secrets


def image_tag(short_sha: str) -> str:
    """Tag of the MLflow image built for the cluster: ``kind-<short sha>``."""
    return f"kind-{short_sha}"


def overlay_kustomization(
    core_dir: Path, overlay_dir: Path, mlflow_tag: str, s3_config_sha: str | None = None
) -> str:
    """kustomization.yaml of a temporary overlay: the mlflow image tag and, when given, the
    sha256 of the SeaweedFS identity file as a pod-template annotation (a changed file
    restarts the pod, which reads it only at start-up)."""
    try:
        base = Path(os.path.relpath(core_dir, overlay_dir)).as_posix()
    except ValueError:  # different drives on Windows
        base = core_dir.as_posix()
    text = (
        "apiVersion: kustomize.config.k8s.io/v1beta1\n"
        "kind: Kustomization\n"
        f"resources:\n  - {json.dumps(base)}\n"
        f"images:\n  - name: {MLFLOW_IMAGE}\n    newTag: {json.dumps(mlflow_tag)}\n"
    )
    if s3_config_sha:
        patch = {
            "apiVersion": "apps/v1",
            "kind": "StatefulSet",
            "metadata": {"name": "seaweedfs"},
            "spec": {
                "template": {"metadata": {"annotations": {S3_CONFIG_ANNOTATION: s3_config_sha}}}
            },
        }
        text += (
            "patches:\n"
            "  - target: { kind: StatefulSet, name: seaweedfs }\n"
            f"    patch: {json.dumps(json.dumps(patch))}\n"
        )
    return text


def argocd_helm_args() -> list[str]:
    """Arguments of ``helm upgrade --install`` for Argo CD (without the binary)."""
    return [
        "upgrade",
        "--install",
        ARGOCD_RELEASE,
        ARGOCD_CHART,
        "--version",
        ARGOCD_CHART_VERSION,
        "--namespace",
        ARGOCD_NS,
        "--kube-context",
        CONTEXT,
        "-f",
        str(ARGOCD_VALUES),
        "--wait",
        "--timeout",
        "10m",
    ]


def parse_parameters(items: Sequence[str]) -> dict[str, str]:
    """``NAME=VALUE`` items (``--test-helm-parameter``) as an ordered dict."""
    params: dict[str, str] = {}
    for item in items:
        name, sep, value = item.partition("=")
        if not sep or not name.strip() or not value.strip():
            raise StepError(f"expected NAME=VALUE, got {item!r}")
        params[name.strip()] = value.strip()
    return params


def platform_application_manifest(
    base: dict[str, Any], revision: str, repo_url: str = REPO_URL
) -> dict[str, Any]:
    """A committed Application with ``targetRevision`` set on every source of this repository.

    Chart sources from other Helm repositories keep their pinned chart version; their Helm
    parameters named in :data:`REVISION_PARAMETERS` (git-sync of Airflow) get ``revision`` too.
    """
    doc = copy.deepcopy(base)
    spec = doc["spec"]
    sources = spec["sources"] if "sources" in spec else [spec["source"]]
    if not any(s.get("repoURL") == repo_url for s in sources):
        raise StepError(f"Application {doc['metadata']['name']} has no source in {repo_url}")
    for source in sources:
        if source.get("repoURL") == repo_url:
            source["targetRevision"] = revision
        for param in (source.get("helm") or {}).get("parameters") or []:
            if param.get("name") in REVISION_PARAMETERS:
                param["value"] = revision
    return doc


def revision_parameters(doc: dict[str, Any]) -> dict[str, str]:
    """The Helm parameters of an Application that follow ``--revision`` (name -> value)."""
    spec = doc["spec"]
    sources = spec["sources"] if "sources" in spec else [spec["source"]]
    return {
        p["name"]: str(p["value"])
        for s in sources
        for p in (s.get("helm") or {}).get("parameters") or []
        if p.get("name") in REVISION_PARAMETERS
    }


def application_versions(doc: dict[str, Any], repo_url: str = REPO_URL) -> dict[str, Any]:
    """Chart (name, repository, version) and repository revision of an Application."""
    spec = doc["spec"]
    sources = spec["sources"] if "sources" in spec else [spec["source"]]
    chart_sources = [
        {"chart": s["chart"], "repo_url": s["repoURL"], "version": s["targetRevision"]}
        for s in sources
        if s.get("chart")
    ]
    own = [s for s in sources if s.get("repoURL") == repo_url]
    out = {
        "chart_sources": chart_sources,
        "repository_paths": [s["path"] for s in own if s.get("path")],
        "target_revision": own[0]["targetRevision"] if own else None,
    }
    if revision_parameters(doc):
        out["revision_parameters"] = revision_parameters(doc)
    return out


def read_application() -> dict[str, Any]:
    """The committed Application of the model API (deploy/argocd/apps/model-api.yaml)."""
    import yaml

    return yaml.safe_load(APPLICATION_FILE.read_text(encoding="utf-8"))


def application_manifest(
    base: dict[str, Any], revision: str, parameters: dict[str, str] | None = None
) -> dict[str, Any]:
    """The committed Application with ``targetRevision`` (and test-only parameters) set."""
    doc = copy.deepcopy(base)
    source = doc["spec"]["source"]
    source["targetRevision"] = revision
    if parameters:
        source.setdefault("helm", {})["parameters"] = [
            {"name": k, "value": v} for k, v in parameters.items()
        ]
    return doc


def registry_verdict(version: int, exists: bool, champion: int | None) -> dict[str, Any]:
    """Missing version -> StepError; present but not ``@champion`` -> a warning."""
    if not exists:
        raise StepError(
            f"model version {version} of {MODEL_NAME} (model.version in the values file) "
            "does not exist in the registry; train and register it first, or change "
            "model.version in Git"
        )
    warning = None
    if champion != version:
        warning = (
            f"model version {version} is served but @{CHAMPION_ALIAS} is "
            f"{champion if champion is not None else 'not set'}"
        )
    return {
        "version": version,
        "exists": True,
        "champion_version": champion,
        "is_champion": champion == version,
        "warning": warning,
    }


def training_summary(run: dict[str, Any]) -> dict[str, Any]:
    """The numbers of a ``mlops training run`` summary that the cluster report keeps."""
    metrics = run.get("metrics", {})

    def mae(key: str) -> float | None:
        value = metrics.get(key)
        return value.get("mae") if isinstance(value, dict) else None

    return {
        "batch": run.get("batch"),
        "seed": run.get("seed"),
        "run_id": run.get("run_id"),
        "registered_version": run.get("registered_version"),
        "gate_verdict": (run.get("gate") or {}).get("verdict"),
        "mae": {k: mae(k) for k in metrics if mae(k) is not None},
        "rmse_challenger": (metrics.get("challenger") or {}).get("rmse"),
        "n_trees": run.get("n_trees"),
        "booster_sha256": run.get("booster_sha256"),
        "cost": run.get("cost"),
    }


def compare_with_reference(summary: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    """Is the model trained against the cluster identical to the host reference run?"""
    ref = training_summary(reference)
    same_mae = summary["mae"].get("challenger") == ref["mae"].get("challenger")
    same_booster = summary["booster_sha256"] == ref["booster_sha256"]
    return {
        "reference_run_id": ref["run_id"],
        "mae": {"cluster": summary["mae"], "reference": ref["mae"]},
        "n_trees": {"cluster": summary["n_trees"], "reference": ref["n_trees"]},
        "booster_sha256": {
            "cluster": summary["booster_sha256"],
            "reference": ref["booster_sha256"],
        },
        "identical_mae": same_mae,
        "identical_booster": same_booster,
    }


def utc_stamp(moment: datetime) -> str:
    """``20261112T201500Z`` for file names."""
    return moment.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")


def load_smoke_module() -> ModuleType:
    """scripts/cluster_smoke.py, which holds the Argo CD and Git helpers both scripts use."""
    spec = importlib.util.spec_from_file_location("_cluster_smoke", SMOKE_SCRIPT)
    if spec is None or spec.loader is None:
        raise StepError(f"cannot load {SMOKE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- step recorder
@dataclass
class StepResult:
    """Outcome of one bootstrap step."""

    name: str
    status: str  # ok | skipped | failed
    seconds: float
    detail: dict[str, Any] = field(default_factory=dict)


class Recorder:
    """Runs steps in order, times them and stops at the first failure."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter) -> None:
        self.clock = clock
        self.steps: list[StepResult] = []

    def run(self, name: str, fn: Callable[[], dict[str, Any] | None]) -> dict[str, Any]:
        """Run ``fn``; a returned ``{"skipped": reason}`` marks the step as skipped."""
        log(f"== {name}")
        started = self.clock()
        try:
            detail = fn() or {}
        except Exception as exc:
            seconds = round(self.clock() - started, 2)
            self.steps.append(StepResult(name, "failed", seconds, {"error": str(exc)}))
            log(f"!! {name} failed after {seconds} s: {exc}")
            raise
        seconds = round(self.clock() - started, 2)
        status = "skipped" if "skipped" in detail else "ok"
        self.steps.append(StepResult(name, status, seconds, detail))
        log(f"   {name}: {status} in {seconds} s")
        return detail

    def skip(self, name: str, reason: str) -> None:
        """Record a step that was not run because of a flag."""
        self.steps.append(StepResult(name, "skipped", 0.0, {"skipped": reason}))
        log(f"== {name}: skipped ({reason})")

    def as_list(self) -> list[dict[str, Any]]:
        """JSON-ready list of the step results."""
        return [asdict(s) for s in self.steps]


# --------------------------------------------------------------------------- process helpers
def log(message: str) -> None:
    """Progress line on stderr."""
    print(f"[{datetime.now(UTC).strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


def find_tool(name: str) -> str:
    """Full path of a CLI tool: PATH first, then ``~/.local/bin`` (kind and helm live there)."""
    found = shutil.which(name)
    if found:
        return found
    for candidate in (
        Path.home() / ".local" / "bin" / f"{name}.exe",
        Path.home() / ".local" / "bin" / name,
    ):
        if candidate.is_file():
            return str(candidate)
    raise StepError(f"{name} not found on PATH or in ~/.local/bin")


def run(
    cmd: Sequence[str],
    *,
    input_text: str | None = None,
    check: bool = True,
    capture: bool = True,
    env: dict[str, str] | None = None,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a command (no shell); raise :class:`StepError` with its stderr on failure."""
    proc = subprocess.run(
        list(cmd),
        input=input_text,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=capture,
        env=env,
        timeout=timeout,
        cwd=REPO_ROOT,
        check=False,
    )
    if check and proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip()[-2000:]
        raise StepError(
            f"{Path(cmd[0]).name} {' '.join(cmd[1:3])} exited {proc.returncode}: {tail}"
        )
    return proc


class Tools:
    """Paths of the external tools and thin wrappers that pin the kube context."""

    def __init__(self) -> None:
        self.docker = find_tool("docker")
        self.kind = find_tool("kind")
        self.kubectl = find_tool("kubectl")
        self.helm = find_tool("helm")
        self.git = find_tool("git")

    def kc(self, *args: str, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        """kubectl with ``--context kind-mlops`` (default timeout 5 min)."""
        kwargs.setdefault("timeout", 300)
        return run([self.kubectl, "--context", CONTEXT, *args], **kwargs)


def wait_for(
    predicate: Callable[[], bool], timeout_s: float, what: str, poll: float = 2.0
) -> float:
    """Seconds until ``predicate`` is true; StepError naming ``what`` after ``timeout_s``."""
    started = time.perf_counter()
    while time.perf_counter() - started < timeout_s:
        if predicate():
            return round(time.perf_counter() - started, 2)
        time.sleep(poll)
    raise StepError(f"timed out after {timeout_s} s waiting for {what}")


# --------------------------------------------------------------------------- steps
def cluster_exists(tools: Tools) -> bool:
    """True if kind knows a cluster named ``mlops``."""
    out = run([tools.kind, "get", "clusters"], timeout=60).stdout
    return CLUSTER in out.split()


def current_context(tools: Tools) -> str | None:
    """The kubeconfig's current context, or None."""
    proc = run([tools.kubectl, "config", "current-context"], check=False, timeout=60)
    return proc.stdout.strip() or None if proc.returncode == 0 else None


def step_preflight(tools: Tools) -> dict[str, Any]:
    run([tools.docker, "info", "--format", "{{.ServerVersion}}"], timeout=60)
    created = False
    if not ENV_FILE.is_file():
        shutil.copyfile(ENV_EXAMPLE, ENV_FILE)
        created = True
    versions = {
        "docker": run(
            [tools.docker, "version", "--format", "{{.Server.Version}}"], timeout=60
        ).stdout.strip(),
        "kind": run([tools.kind, "version"], timeout=60).stdout.strip(),
        "kubectl": run([tools.kubectl, "version", "--client"], timeout=60).stdout.splitlines()[0],
        "helm": run([tools.helm, "version", "--short"], timeout=60).stdout.strip(),
        "git": run([tools.git, "--version"], timeout=60).stdout.strip(),
    }
    return {"tools": versions, "env_file_created_from_example": created}


def step_cluster(tools: Tools) -> dict[str, Any]:
    if cluster_exists(tools):
        return {"skipped": "cluster exists"}
    previous = current_context(tools)
    run(
        [tools.kind, "create", "cluster", "--config", str(KIND_CONFIG), "--wait", "180s"],
        timeout=900,
    )
    if previous and previous != CONTEXT:
        run([tools.kubectl, "config", "use-context", previous], timeout=60)
    return {"kubectl_context_restored": previous}


def git_info(tools: Tools) -> dict[str, Any]:
    """Short commit and whether the working tree has uncommitted changes."""
    short = run([tools.git, "rev-parse", "--short", "HEAD"]).stdout.strip()
    full = run([tools.git, "rev-parse", "HEAD"]).stdout.strip()
    dirty = bool(run([tools.git, "status", "--porcelain"]).stdout.strip())
    return {"short": short, "commit": full, "dirty": dirty}


def image_id(tools: Tools, ref: str) -> str:
    """Docker image id (``sha256:...``); with the containerd store it is the index digest."""
    return run(
        [tools.docker, "image", "inspect", "--format", "{{.Id}}", ref], timeout=60
    ).stdout.strip()


def node_image_digests(tools: Tools) -> dict[str, str]:
    """``name -> digest`` of every image in the node's containerd (namespace k8s.io)."""
    listing = run(
        [tools.docker, "exec", NODE_CONTAINER, "ctr", "-n", "k8s.io", "images", "ls"], timeout=120
    ).stdout
    return parse_ctr_images(listing)


def parse_ctr_images(listing: str) -> dict[str, str]:
    """``ref -> digest`` from the table printed by ``ctr images ls`` (REF TYPE DIGEST ...)."""
    digests: dict[str, str] = {}
    for line in listing.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 3 and parts[2].startswith("sha256:"):
            digests[parts[0]] = parts[2]
    return digests


def step_images(tools: Tools, tag: str, build: bool) -> dict[str, Any]:
    """Build (unless ``build`` is false) and load the MLflow server image; nothing else."""
    ref = f"{MLFLOW_IMAGE}:{tag}"
    detail: dict[str, Any] = {"image": ref, "built": build}
    if build:
        started = time.perf_counter()
        run(
            [
                tools.docker,
                "build",
                *NO_ATTESTATIONS,
                "-t",
                ref,
                str(REPO_ROOT / "docker" / "mlflow"),
            ],
            timeout=3600,
        )
        detail["mlflow_build_s"] = round(time.perf_counter() - started, 2)
    wanted = image_id(tools, ref)
    detail["image_id"] = wanted
    if node_image_digests(tools).get(f"docker.io/library/{ref}") == wanted:
        detail["loaded"] = False
        return detail
    started = time.perf_counter()
    run([tools.kind, "load", "docker-image", ref, "--name", CLUSTER], timeout=1800)
    detail["loaded"] = True
    detail["kind_load_s"] = round(time.perf_counter() - started, 2)
    return detail


def step_secrets(tools: Tools) -> dict[str, Any]:
    env = read_env_file(ENV_FILE)
    secrets = build_secrets(env)  # fails before touching the cluster
    app_secret, github_app = github_app_secret(env)
    if app_secret is not None:
        secrets.append(app_secret)
    tools.kc("apply", "-f", str(CORE_DIR / "namespaces.yaml"))
    manifest = json.dumps({"apiVersion": "v1", "kind": "List", "items": secrets})
    tools.kc("apply", "-f", "-", input_text=manifest)  # kubectl prints names only
    if app_secret is None:  # a key removed from deploy/.env disables promotion again
        tools.kc("-n", CORE_NS, "delete", "secret", GITHUB_APP_SECRET, "--ignore-not-found")
    log(f"   GitHub App (promotion pull requests): {github_app}")
    return {
        "secrets": [f"{s['metadata']['namespace']}/{s['metadata']['name']}" for s in secrets],
        "github_app": github_app,
    }


def wait_http(url: str, timeout_s: float) -> float:
    """Poll ``url`` until it answers 200; return the seconds it took."""
    started = time.perf_counter()
    last = ""
    while time.perf_counter() - started < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return round(time.perf_counter() - started, 2)
        except OSError as exc:
            last = str(exc)
        time.sleep(2)
    raise StepError(f"{url} not healthy after {timeout_s} s: {last}")


def step_core(tools: Tools, tag: str) -> dict[str, Any]:
    for job in ("create-buckets", "airflow-db-init"):  # Jobs are immutable: run them anew
        tools.kc("-n", CORE_NS, "delete", "job", job, "--ignore-not-found", "--wait")
    with tempfile.TemporaryDirectory(prefix="mlops-kind-overlay-") as tmp:
        overlay = Path(tmp)
        (overlay / "kustomization.yaml").write_text(
            overlay_kustomization(
                CORE_DIR, overlay, tag, s3_config_sha256(read_env_file(ENV_FILE))
            ),
            encoding="utf-8",
        )
        applied = tools.kc("apply", "-k", str(overlay)).stdout.strip().splitlines()
    waits = {}
    for kind, name, timeout in (
        ("statefulset", "postgres", "300s"),
        ("statefulset", "seaweedfs", "300s"),
    ):
        started = time.perf_counter()
        tools.kc(
            "-n",
            CORE_NS,
            "rollout",
            "status",
            f"{kind}/{name}",
            f"--timeout={timeout}",
            timeout=400,
        )
        waits[name] = round(time.perf_counter() - started, 2)
    started = time.perf_counter()
    tools.kc(
        "-n",
        CORE_NS,
        "wait",
        "--for=condition=complete",
        "job/create-buckets",
        "--timeout=600s",
        timeout=700,
    )
    waits["create-buckets"] = round(time.perf_counter() - started, 2)
    started = time.perf_counter()
    tools.kc(
        "-n",
        CORE_NS,
        "wait",
        "--for=condition=complete",
        "job/airflow-db-init",
        "--timeout=600s",
        timeout=700,
    )
    waits["airflow-db-init"] = round(time.perf_counter() - started, 2)
    started = time.perf_counter()
    tools.kc("-n", CORE_NS, "rollout", "status", "deployment/mlflow", "--timeout=600s", timeout=700)
    waits["mlflow"] = round(time.perf_counter() - started, 2)
    waits["mlflow_http_from_host"] = wait_http(f"{MLFLOW_HOST_URI}/health", 120)
    return {"applied": applied, "wait_seconds": waits}


def host_mlflow_env() -> dict[str, str]:
    """Environment for host-side ``mlops`` commands against the in-cluster MLflow."""
    env = dict(os.environ)
    env.update(
        {
            "MLOPS_MLFLOW_TRACKING_URI": MLFLOW_HOST_URI,
            "MLFLOW_TRACKING_URI": MLFLOW_HOST_URI,
            "MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD": "false",
            "MLOPS_STORAGE_KIND": "local",
            "PYTHONIOENCODING": "utf-8",
        }
    )
    env.pop("MLOPS_MLFLOW_ARTIFACT_LOCATION", None)  # use the server's proxied artefact root
    return env


def seed_env(secrets: dict[str, str], base: dict[str, str] | None = None) -> dict[str, str]:
    """Environment of the seed commands: in-cluster MLflow and the cluster's object store.

    The storage is ``s3`` at the object store's host port with the full-access key of
    ``deploy/.env`` (``MLOPS_S3_*`` for the framework, ``AWS_*`` for DVC); ``MLOPS_STORAGE_ROOT``
    is removed, so nothing points at the local data/ folder.
    """
    missing = [k for k in ("S3_ACCESS_KEY_ID", "S3_SECRET_ACCESS_KEY") if not secrets.get(k)]
    if missing:
        raise StepError(f"{ENV_FILE.name}: missing {', '.join(missing)}")
    env = host_mlflow_env() if base is None else dict(base)
    region = secrets.get("S3_REGION") or "us-east-1"
    env.update(
        {
            "MLOPS_MLFLOW_TRACKING_URI": MLFLOW_HOST_URI,
            "MLFLOW_TRACKING_URI": MLFLOW_HOST_URI,
            "MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD": "false",
            "PYTHONIOENCODING": "utf-8",
            "MLOPS_STORAGE_KIND": "s3",
            "MLOPS_S3_ENDPOINT_URL": OBJECT_STORE_HOST_URI,
            "MLOPS_S3_REGION": region,
            "MLOPS_S3_ACCESS_KEY_ID": secrets["S3_ACCESS_KEY_ID"],
            "MLOPS_S3_SECRET_ACCESS_KEY": secrets["S3_SECRET_ACCESS_KEY"],
            "AWS_ACCESS_KEY_ID": secrets["S3_ACCESS_KEY_ID"],
            "AWS_SECRET_ACCESS_KEY": secrets["S3_SECRET_ACCESS_KEY"],
            "AWS_DEFAULT_REGION": region,
        }
    )
    for key in ("MLOPS_STORAGE_ROOT", "MLOPS_MLFLOW_ARTIFACT_LOCATION", "MLOPS_CONFIG_DIR"):
        env.pop(key, None)
    return env


def seed_month_commands(month: str, mirror: Path) -> list[tuple[str, list[str]]]:
    """``(name, mlops arguments)`` that bring one month from the mirror to a feature table."""
    return [
        ("ingest", ["ingestion", "ingest", "--month", month, "--source", str(mirror), "--json"]),
        ("validate", ["validation", "run", "--month", month, "--json"]),
        ("features", ["features", "build", "--month", month]),
    ]


def seed_mirror(arg: Path | None, environ: dict[str, str] | None = None) -> Path | None:
    """The TLC mirror folder: ``--mirror``, else ``TLC_MIRROR``, else ``None``."""
    if arg is not None:
        return arg
    value = (os.environ if environ is None else environ).get(MIRROR_ENV, "").strip()
    return Path(value) if value else None


def months_without_features(exists: Callable[[str, str], bool], months: Sequence[str]) -> list[str]:
    """The months whose feature table is not in the stage ``features`` (``exists(stage, key)``)."""
    return [m for m in months if not exists("features", f"green/{m}/features.parquet")]


def cluster_store_exists(env: dict[str, str]) -> Callable[[str, str], bool]:
    """``exists(stage, key)`` of the cluster's object store (framework DataStore, s3 settings)."""
    from mlops_framework.common.config import (
        EnvOverrides,
        apply_env_overrides,
        load_base_config,
    )
    from mlops_framework.common.storage import DataStore

    names = (
        "MLOPS_STORAGE_KIND",
        "MLOPS_S3_ENDPOINT_URL",
        "MLOPS_S3_REGION",
        "MLOPS_S3_ACCESS_KEY_ID",
        "MLOPS_S3_SECRET_ACCESS_KEY",
    )
    overrides = EnvOverrides(**{n.removeprefix("MLOPS_").lower(): env[n] for n in names})
    cfg = apply_env_overrides(load_base_config(apply_env=False), overrides)
    return DataStore.from_settings(cfg.storage).exists


def run_json(cmd: Sequence[str], env: dict[str, str], timeout: float) -> Any:
    """Run a command; its stdout parsed as JSON (one document, or JSON lines as a list)."""
    out = run(cmd, env=env, timeout=timeout).stdout.strip()
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        return [json.loads(line) for line in out.splitlines() if line.strip()]


def seed_data(
    env: dict[str, str], mirror: Path | None, exists: Callable[[str, str], bool]
) -> dict[str, Any]:
    """Ingest, validate and build features for every seed month missing in the cluster."""
    todo = months_without_features(exists, SEED_MONTHS)
    detail: dict[str, Any] = {
        "months": list(SEED_MONTHS),
        "already_stored": [m for m in SEED_MONTHS if m not in todo],
        "seeded": {},
    }
    if not todo:
        return detail
    if mirror is None or not mirror.is_dir():
        raise StepError(
            f"months {', '.join(todo)} are not in the cluster store: give the TLC mirror with "
            f"--mirror or {MIRROR_ENV} (got {mirror})"
        )
    for month in todo:
        results: dict[str, Any] = {}
        for name, args in seed_month_commands(month, mirror):
            started = time.perf_counter()
            results[name] = run_json([*mlops_cli(), *args], env, timeout=1800)
            results[f"{name}_seconds"] = round(time.perf_counter() - started, 2)
        if results["validate"].get("contract_failed"):
            raise StepError(f"seed month {month} failed the data contract")
        detail["seeded"][month] = results
    return detail


def use_cluster_mlflow(tracking_uri: str = MLFLOW_HOST_URI) -> None:
    """Point this process's MLflow client at the in-cluster server."""
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
    from mlops_framework.common.mlflow_env import prepare_mlflow_client_env

    prepare_mlflow_client_env()
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)


def champion_version(tracking_uri: str = MLFLOW_HOST_URI) -> int | None:
    """Version number behind ``@champion``; None only if the registry says it does not exist.

    Same semantics as ``mlops_framework.training.tracking.version_by_alias``: any other
    registry error (server down, HTTP 5xx, timeout) propagates and stops the bootstrap.
    """
    use_cluster_mlflow(tracking_uri)
    from mlops_framework.training.tracking import version_by_alias

    mv = version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
    return None if mv is None else int(mv.version)


def version_exists(version: int, tracking_uri: str = MLFLOW_HOST_URI) -> bool:
    """True if ``version`` of the model is registered; other registry errors propagate."""
    use_cluster_mlflow(tracking_uri)
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    try:
        MlflowClient().get_model_version(MODEL_NAME, str(version))
    except MlflowException as exc:
        if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
            return False
        raise
    return True


def mlops_cli() -> list[str]:
    """Command prefix of the ``mlops`` CLI of this environment."""
    found = shutil.which("mlops")
    return [found] if found else [find_tool("uv"), "run", "mlops"]


def step_seed(
    batch: str,
    stamp: str,
    retrain: bool,
    reference: Path | None,
    *,
    train: bool = True,
    mirror: Path | None = None,
) -> dict[str, Any]:
    """Seed the cluster stores and, if needed, train and bootstrap the first champion."""
    env = seed_env(read_env_file(ENV_FILE))
    detail: dict[str, Any] = {
        "data": seed_data(env, seed_mirror(mirror), cluster_store_exists(env)),
        "store": OBJECT_STORE_HOST_URI,
    }
    existing = champion_version()
    if existing is not None and not retrain:
        started = time.perf_counter()
        detail["skipped_training"] = f"registry already has @{CHAMPION_ALIAS} = version {existing}"
        detail["publish_reference"] = run_json(
            [*mlops_cli(), "monitoring", "publish-reference", "--version", str(existing)],
            env,
            timeout=600,
        )
        detail["publish_reference_seconds"] = round(time.perf_counter() - started, 2)
        return detail
    if not train:
        detail["skipped_training"] = "--skip-train"
        return detail
    out = REPORT_DIR / f"train-{batch}-{stamp}.json"
    started = time.perf_counter()
    run(
        [*mlops_cli(), "training", "run", "--batch", batch, "--output", str(out)],
        env=env,
        timeout=7200,
    )
    train_s = round(time.perf_counter() - started, 2)
    summary = training_summary(json.loads(out.read_text(encoding="utf-8")))
    detail.update({"train_seconds": train_s, "training": summary, "output": out.name})
    version = summary["registered_version"]
    if version is None:
        raise StepError(
            f"training run {summary['run_id']} registered no version "
            f"(gate: {summary['gate_verdict']})"
        )
    if existing is None:
        started = time.perf_counter()
        detail["bootstrap_champion"] = run_json(
            [*mlops_cli(), "registry", "bootstrap-champion", "--version", str(version)],
            env,
            timeout=600,
        )
        detail["bootstrap_champion_seconds"] = round(time.perf_counter() - started, 2)
    if reference is not None:
        detail["reference_comparison"] = compare_with_reference(
            summary, json.loads(reference.read_text(encoding="utf-8"))
        )
    return detail


def helm_release_info(tools: Tools, release: str, namespace: str) -> dict[str, Any]:
    """Chart and app version of a Helm release (``helm list -o json``)."""
    out = run(
        [tools.helm, "list", "-n", namespace, "--kube-context", CONTEXT, "-o", "json"], timeout=120
    ).stdout
    for item in json.loads(out or "[]"):
        if item.get("name") == release:
            return {
                "chart": item.get("chart"),
                "app_version": item.get("app_version"),
                "revision": item.get("revision"),
                "status": item.get("status"),
            }
    raise StepError(f"helm release {release} not found in namespace {namespace}")


def step_argocd(tools: Tools) -> dict[str, Any]:
    started = time.perf_counter()
    run([tools.helm, *argocd_helm_args()], timeout=900)
    helm_s = round(time.perf_counter() - started, 2)
    workloads = json.loads(
        tools.kc("-n", ARGOCD_NS, "get", "deployments,statefulsets", "-o", "json").stdout
    )["items"]
    waits = {}
    for item in workloads:
        name = f"{item['kind'].lower()}/{item['metadata']['name']}"
        started = time.perf_counter()
        tools.kc("-n", ARGOCD_NS, "rollout", "status", name, "--timeout=300s", timeout=400)
        waits[name] = {
            "replicas": item["spec"].get("replicas"),
            "seconds": round(time.perf_counter() - started, 2),
        }
    ui_s = wait_http(f"{ARGOCD_HOST_URI}/healthz", 180)
    log(f"   Argo CD UI: {ARGOCD_HOST_URI} (user admin); password: {ADMIN_PASSWORD_HINT}")
    return {
        "chart": ARGOCD_CHART,
        "chart_version": ARGOCD_CHART_VERSION,
        "release": helm_release_info(tools, ARGOCD_RELEASE, ARGOCD_NS),
        "helm_seconds": helm_s,
        "workloads": waits,
        "ui": ARGOCD_HOST_URI,
        "ui_healthz_seconds": ui_s,
    }


def step_platform_apps(tools: Tools, smoke: ModuleType, revision: str) -> dict[str, Any]:
    """Apply the platform Applications in PLATFORM_APPS order; each must be Synced and Healthy
    at the head commit of ``revision`` (sources of this repository) before the next one."""
    import yaml

    try:
        sha = smoke.remote_head(REPO_URL, revision)
    except Exception as exc:
        raise StepError(f"cannot resolve {revision} in {REPO_URL}: {exc}") from exc
    apps: dict[str, Any] = {}
    for name in PLATFORM_APPS:
        base = yaml.safe_load((APPS_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
        doc = platform_application_manifest(base, revision)
        tools.kc("apply", "-f", "-", input_text=json.dumps(doc))
        applied = time.perf_counter()
        tools.kc(
            "-n",
            ARGOCD_NS,
            "annotate",
            "application",
            name,
            "argocd.argoproj.io/refresh=normal",
            "--overwrite",
        )
        last: dict[str, Any] = {}

        def done(name: str = name, last: dict[str, Any] = last) -> bool:
            app = json.loads(
                tools.kc("-n", ARGOCD_NS, "get", "application", name, "-o", "json").stdout
            )
            last["app"] = smoke.app_overview(app)
            return smoke.synced_at(app, REPO_URL, sha)

        try:
            wait_for(done, PLATFORM_APP_TIMEOUT_S, f"Application {name} to be Synced and Healthy")
        except StepError as exc:
            raise StepError(f"{exc}; last state: {last.get('app')}") from exc
        seconds = round(time.perf_counter() - applied, 2)
        log(f"   {name}: Synced and Healthy after {seconds} s")
        if name == "airflow":
            log(
                f"   Airflow UI: {AIRFLOW_HOST_URI} (login AIRFLOW_ADMIN_USER / "
                f"AIRFLOW_ADMIN_PASSWORD of {ENV_FILE.name})"
            )
        apps[name] = {
            **application_versions(doc),
            "sync_status": last["app"]["sync_status"],
            "health_status": last["app"]["health_status"],
            "synced_revisions": last["app"]["revisions"],
            "seconds_applied_to_synced_healthy": seconds,
        }
    return {
        "repo_url": REPO_URL,
        "target_revision": revision,
        "head_sha": sha,
        "applications": apps,
    }


def step_application(
    tools: Tools, smoke: ModuleType, revision: str, test_params: dict[str, str]
) -> dict[str, Any]:
    base = read_application()
    source = base["spec"]["source"]
    repo = source["repoURL"]
    try:
        sha = smoke.remote_head(repo, revision)
        values_path = smoke.values_file_path(source)
        values = smoke.fetch_values(repo, sha, values_path)
    except Exception as exc:
        raise StepError(f"cannot read the values file at {revision} of {repo}: {exc}") from exc
    try:
        version, version_source = smoke.effective_model_version(values, test_params)
        image = smoke.expected_image(values)
    except ValueError as exc:
        raise StepError(f"{values_path} at {revision} ({sha[:7]}): {exc}") from exc
    if version is None:
        raise StepError(f"{values_path} at {revision} ({sha[:7]}) sets no model.version")
    registry = registry_verdict(version, version_exists(version), champion_version())
    if registry["warning"]:
        log(f"   WARNING: {registry['warning']}")

    doc = application_manifest(base, revision, test_params)
    tools.kc("apply", "-f", "-", input_text=json.dumps(doc))
    applied = time.perf_counter()
    if not test_params:  # drop overrides left on the object by an earlier (test) run
        tools.kc(
            "-n",
            ARGOCD_NS,
            "patch",
            "application",
            APP_NAME,
            "--type",
            "merge",
            "-p",
            json.dumps({"spec": {"source": {"helm": {"parameters": None}}}}),
        )
    tools.kc(
        "-n",
        ARGOCD_NS,
        "annotate",
        "application",
        APP_NAME,
        "argocd.argoproj.io/refresh=normal",
        "--overwrite",
    )

    last: dict[str, Any] = {}

    def done() -> bool:
        app = json.loads(
            tools.kc("-n", ARGOCD_NS, "get", "application", APP_NAME, "-o", "json").stdout
        )
        last["app"] = smoke.app_summary(app)
        if not smoke.synced_and_healthy(last["app"], sha):
            return False
        ro = tools.kc("-n", SERVING_NS, "get", "rollout", APP_NAME, "-o", "json", check=False)
        if ro.returncode != 0 or not smoke.rollout_settled(json.loads(ro.stdout)):
            return False
        pods = json.loads(
            tools.kc(
                "-n",
                SERVING_NS,
                "get",
                "pods",
                "-l",
                "app.kubernetes.io/name=model-api",
                "-o",
                "json",
            ).stdout
        )["items"]
        live = [p for p in pods if not p["metadata"].get("deletionTimestamp")]
        last["images"] = sorted({c["image"] for p in live for c in p["spec"]["containers"]})
        last["image_ids"] = sorted(
            {s.get("imageID") for p in live for s in p["status"].get("containerStatuses", [])}
        )
        return bool(live) and last["images"] == [image] and all(smoke.is_ready(p) for p in live)

    try:
        wait_for(done, APPLICATION_TIMEOUT_S, "the Application to be Synced and Healthy")
    except StepError as exc:
        raise StepError(f"{exc}; last state: {last}") from exc
    seconds = round(time.perf_counter() - applied, 2)
    return {
        "repo_url": repo,
        "target_revision": revision,
        "head_sha": sha,
        "values_file": values_path,
        "model_version": version,
        "model_version_source": version_source,
        "test_only_helm_parameters": test_params or None,
        "registry": registry,
        "expected_image": image,
        "pod_images": last.get("images"),
        "pod_image_ids": last.get("image_ids"),
        "sync_status": last["app"]["sync_status"],
        "health_status": last["app"]["health_status"],
        "synced_revision": last["app"]["synced_revision"],
        "seconds_applied_to_synced_healthy_ready": seconds,
    }


def step_smoke(version: int, stamp: str) -> dict[str, Any]:
    out = REPORT_DIR / f"smoke-{stamp}.json"
    proc = run(
        [
            sys.executable,
            str(SMOKE_SCRIPT),
            "smoke",
            "--expect-version",
            str(version),
            "--out",
            str(out),
        ],
        timeout=600,
        check=False,
    )
    if not out.is_file():
        raise StepError(f"smoke wrote no report (exit {proc.returncode}): {proc.stderr[-1500:]}")
    result = json.loads(out.read_text(encoding="utf-8"))
    failed = [c["name"] for c in result["checks"] if not c["ok"]]
    if failed or proc.returncode != 0:
        raise StepError(f"smoke checks failed: {failed} (see {out.name})")
    return {
        "ok": result.get("ok"),
        "output": out.name,
        "checks": [c["name"] for c in result["checks"]],
    }


# --------------------------------------------------------------------------- main
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Command-line flags."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--destroy", action="store_true", help="delete the kind cluster and exit")
    p.add_argument(
        "--skip-build", action="store_true", help="use the existing mlops-mlflow:<tag> image"
    )
    p.add_argument(
        "--skip-train", action="store_true", help="never train; the registry must have @champion"
    )
    p.add_argument("--retrain", action="store_true", help="train even if @champion exists")
    p.add_argument(
        "--skip-deploy",
        action="store_true",
        help="stop after seeding the registry (no Argo CD, no Application)",
    )
    p.add_argument("--skip-smoke", action="store_true", help="do not run the smoke test")
    p.add_argument("--batch", default="2023-12", help="training batch of the initial champion")
    p.add_argument(
        "--revision",
        default=DEFAULT_REVISION,
        help="git ref (branch, tag or SHA) the Application tracks (default main); "
        "the ref must be pushed to GitHub",
    )
    p.add_argument(
        "--test-helm-parameter",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="TEST ONLY: a Helm parameter override set on the Application object "
        "(never in Git); recorded in the report",
    )
    p.add_argument("--reference", type=Path, help="host reference run JSON to compare with")
    p.add_argument(
        "--mirror",
        type=Path,
        help=f"local TLC mirror (TLC layout) for the seed months (default: ${MIRROR_ENV})",
    )
    p.add_argument("--tag", help="MLflow image tag (default kind-<short sha>)")
    return p.parse_args(argv)


def destroy(tools: Tools) -> int:
    """Delete the cluster (its volumes live in the node container and go with it)."""
    if not cluster_exists(tools):
        log("cluster does not exist")
        return 0
    run([tools.kind, "delete", "cluster", "--name", CLUSTER], timeout=600)
    log("cluster deleted")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the bootstrap; exit code 0 only if every step that ran succeeded."""
    args = parse_args(argv)
    tools = Tools()
    if args.destroy:
        return destroy(tools)
    test_params = parse_parameters(args.test_helm_parameter)
    started_at = datetime.now(UTC)
    stamp = utc_stamp(started_at)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    rec = Recorder()
    git = git_info(tools)
    tag = args.tag or image_tag(git["short"])
    state: dict[str, Any] = {
        "mlflow_image_tag": tag,
        "revision": args.revision,
        "test_only_helm_parameters": test_params or None,
    }
    t0 = time.perf_counter()
    ok = False
    try:
        smoke = load_smoke_module()
        rec.run("preflight", lambda: step_preflight(tools))
        rec.run("cluster", lambda: step_cluster(tools))
        rec.run("images", lambda: step_images(tools, tag, build=not args.skip_build))
        rec.run("secrets", lambda: step_secrets(tools))
        rec.run("core", lambda: step_core(tools, tag))
        rec.run(
            "seed",
            lambda: step_seed(
                args.batch,
                stamp,
                args.retrain,
                args.reference,
                train=not args.skip_train,
                mirror=args.mirror,
            ),
        )
        if args.skip_deploy:
            for name in ("argocd", "platform-apps", "application", "smoke"):
                rec.skip(name, "--skip-deploy")
        else:
            argo = rec.run("argocd", lambda: step_argocd(tools))
            state["argocd"] = {
                "chart_version": argo["chart_version"],
                "app_version": argo["release"]["app_version"],
                "ui": argo["ui"],
            }
            platform = rec.run(
                "platform-apps", lambda: step_platform_apps(tools, smoke, args.revision)
            )
            state["applications"] = {
                name: {
                    k: info[k]
                    for k in (
                        "chart_sources",
                        "repository_paths",
                        "target_revision",
                        "sync_status",
                        "health_status",
                        "seconds_applied_to_synced_healthy",
                    )
                }
                for name, info in platform["applications"].items()
            }
            app = rec.run(
                "application", lambda: step_application(tools, smoke, args.revision, test_params)
            )
            state["application"] = {
                k: app[k]
                for k in (
                    "target_revision",
                    "head_sha",
                    "sync_status",
                    "health_status",
                    "synced_revision",
                    "seconds_applied_to_synced_healthy_ready",
                    "pod_images",
                    "model_version",
                    "model_version_source",
                )
            }
            state["applications"]["model-api"] = {
                **application_versions(application_manifest(read_application(), args.revision)),
                "sync_status": app["sync_status"],
                "health_status": app["health_status"],
                "seconds_applied_to_synced_healthy": app["seconds_applied_to_synced_healthy_ready"],
            }
            if args.skip_smoke:
                rec.skip("smoke", "--skip-smoke")
            else:
                rec.run("smoke", lambda: step_smoke(app["model_version"], stamp))
        ok = True
    except Exception as exc:  # recorded per step; the report is still written
        state["error"] = str(exc)
    finally:
        total = round(time.perf_counter() - t0, 2)
        report = {
            "cluster": CLUSTER,
            "started_utc": started_at.isoformat(),
            "finished_utc": datetime.now(UTC).isoformat(),
            "ok": ok,
            "total_seconds": total,
            "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "git": git,
            "state": state,
            "steps": rec.as_list(),
            "note": "timings taken on a shared machine while other jobs were running",
        }
        path = REPORT_DIR / f"bootstrap-{stamp}.json"
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        log(f"report: {path.relative_to(REPO_ROOT).as_posix()} (ok={ok}, total {total} s)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
