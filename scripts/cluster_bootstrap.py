"""Rebuild the local kind cluster "mlops" from nothing (milestone M2), or delete it.

Steps (each one is timed; the report goes to ``reports/cluster/bootstrap-<UTC>.json``):

1. ``preflight``  -- docker, kind, kubectl and helm are found; ``deploy/.env`` exists (it is
   copied from ``deploy/.env.example`` on the first run).
2. ``cluster``    -- ``kind create cluster --config deploy/kind/cluster.yaml`` unless the
   cluster exists. The current kubectl context is restored afterwards; every command here
   passes ``--context kind-mlops`` explicitly.
3. ``images``     -- build ``mlops-mlflow:kind-<sha>`` (docker/mlflow) and
   ``mlops-model-api:kind-<sha>`` (services/model-api/Dockerfile, repo root as context).
4. ``load``       -- ``kind load docker-image`` both images (skipped when the node already
   has the same image id) and record the model-api image under its digest in the node's
   containerd, so the chart can reference it as ``mlops-model-api@sha256:...``.
5. ``secrets``    -- namespaces, then the Secrets ``postgres-credentials`` and
   ``s3-credentials`` (namespace mlops-core) from ``deploy/.env``.
6. ``core``       -- ``kubectl apply -k`` on a temporary overlay of ``deploy/core`` that sets the
   mlflow image tag; wait for PostgreSQL, SeaweedFS, the bucket job and MLflow.
7. ``seed``       -- unless the registry already has ``@champion``: on the host,
   ``mlops training run --batch 2023-12`` against the in-cluster MLflow with the local data/,
   then ``mlops registry bootstrap-champion --version <registered version>``.
8. ``resolve``    -- the champion's version NUMBER from MLflow.
9. ``deploy``     -- ``helm upgrade --install model-api deploy/charts/model-api`` with that number.
10. ``smoke``     -- ``scripts/cluster_smoke.py smoke --expect-version <n>``.

Usage (repository root)::

    uv run python scripts/cluster_bootstrap.py                  # full rebuild, safe to re-run
    uv run python scripts/cluster_bootstrap.py --skip-train     # never train (registry seeded)
    uv run python scripts/cluster_bootstrap.py --destroy        # delete the cluster
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY = REPO_ROOT / "deploy"
KIND_CONFIG = DEPLOY / "kind" / "cluster.yaml"
KIND_VALUES = DEPLOY / "kind" / "model-api-values.yaml"
CORE_DIR = DEPLOY / "core"
CHART_DIR = DEPLOY / "charts" / "model-api"
ENV_FILE = DEPLOY / ".env"
ENV_EXAMPLE = DEPLOY / ".env.example"
REPORT_DIR = REPO_ROOT / "reports" / "cluster"
SMOKE_SCRIPT = REPO_ROOT / "scripts" / "cluster_smoke.py"

CLUSTER = "mlops"
CONTEXT = f"kind-{CLUSTER}"
NODE_CONTAINER = f"{CLUSTER}-control-plane"
CORE_NS = "mlops-core"
SERVING_NS = "serving"
RELEASE = "model-api"
MLFLOW_HOST_URI = "http://127.0.0.1:15000"
MODEL_NAME = "nyc-green-duration"
CHAMPION_ALIAS = "champion"
MLFLOW_IMAGE = "mlops-mlflow"
API_IMAGE = "mlops-model-api"

# BuildKit adds a provenance attestation with build timestamps by default, so every build,
# even a full cache hit, gets a new image id and would be loaded into the node again.
NO_ATTESTATIONS = ("--provenance=false", "--sbom=false")

SECRET_KEYS: dict[str, tuple[str, ...]] = {
    "postgres-credentials": (
        "POSTGRES_SUPERUSER",
        "POSTGRES_SUPERUSER_PASSWORD",
        "MLFLOW_DB_NAME",
        "MLFLOW_DB_USER",
        "MLFLOW_DB_PASSWORD",
    ),
    "s3-credentials": ("S3_ACCESS_KEY_ID", "S3_SECRET_ACCESS_KEY", "S3_REGION"),
}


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


def build_secrets(env: dict[str, str], namespace: str = CORE_NS) -> list[dict[str, Any]]:
    """The two Secret manifests of the core services, from the env-file values."""
    secrets = []
    for name, keys in SECRET_KEYS.items():
        missing = [k for k in keys if not env.get(k)]
        if missing:
            raise StepError(f"{ENV_FILE.name}: missing values for {', '.join(missing)}")
        secrets.append(
            {
                "apiVersion": "v1",
                "kind": "Secret",
                "type": "Opaque",
                "metadata": {
                    "name": name,
                    "namespace": namespace,
                    "labels": {"app.kubernetes.io/part-of": "mlops-framework"},
                },
                "stringData": {k: env[k] for k in keys},
            }
        )
    return secrets


def image_tag(short_sha: str) -> str:
    """Tag of the images built for the cluster: ``kind-<short sha>``."""
    return f"kind-{short_sha}"


def overlay_kustomization(core_dir: Path, overlay_dir: Path, mlflow_tag: str) -> str:
    """kustomization.yaml of a temporary overlay that only sets the mlflow image tag."""
    try:
        base = Path(os.path.relpath(core_dir, overlay_dir)).as_posix()
    except ValueError:  # different drives on Windows
        base = core_dir.as_posix()
    return (
        "apiVersion: kustomize.config.k8s.io/v1beta1\n"
        "kind: Kustomization\n"
        f"resources:\n  - {json.dumps(base)}\n"
        f"images:\n  - name: {MLFLOW_IMAGE}\n    newTag: {json.dumps(mlflow_tag)}\n"
    )


def helm_args(
    *,
    image_tag_value: str,
    model_version: int,
    image_digest: str | None = None,
    replicas: int = 1,
    extra_set: Sequence[str] = (),
) -> list[str]:
    """Arguments of ``helm upgrade --install`` for the model API (without the binary)."""
    if model_version < 1:
        raise StepError(f"model version must be a positive number, got {model_version}")
    args = [
        "upgrade",
        "--install",
        RELEASE,
        str(CHART_DIR),
        "--namespace",
        SERVING_NS,
        "--kube-context",
        CONTEXT,
        "-f",
        str(KIND_VALUES),
        "--set",
        f"image.tag={image_tag_value}",
        "--set",
        f"model.version={model_version}",
        "--set",
        f"replicaCount={replicas}",
        "--wait",
        "--timeout",
        "10m",
    ]
    if image_digest:
        args += ["--set", f"image.digest={image_digest}"]
    for item in extra_set:
        args += ["--set", item]
    return args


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
        """kubectl with ``--context kind-mlops``."""
        return run([self.kubectl, "--context", CONTEXT, *args], **kwargs)


# --------------------------------------------------------------------------- steps
def cluster_exists(tools: Tools) -> bool:
    """True if kind knows a cluster named ``mlops``."""
    out = run([tools.kind, "get", "clusters"]).stdout
    return CLUSTER in out.split()


def current_context(tools: Tools) -> str | None:
    """The kubeconfig's current context, or None."""
    proc = run([tools.kubectl, "config", "current-context"], check=False)
    return proc.stdout.strip() or None if proc.returncode == 0 else None


def step_preflight(tools: Tools) -> dict[str, Any]:
    run([tools.docker, "info", "--format", "{{.ServerVersion}}"])
    created = False
    if not ENV_FILE.is_file():
        shutil.copyfile(ENV_EXAMPLE, ENV_FILE)
        created = True
    versions = {
        "docker": run([tools.docker, "version", "--format", "{{.Server.Version}}"]).stdout.strip(),
        "kind": run([tools.kind, "version"]).stdout.strip(),
        "kubectl": run([tools.kubectl, "version", "--client"]).stdout.splitlines()[0],
        "helm": run([tools.helm, "version", "--short"]).stdout.strip(),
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
        run([tools.kubectl, "config", "use-context", previous])
    return {"kubectl_context_restored": previous}


def git_info(tools: Tools) -> dict[str, Any]:
    """Short commit and whether the working tree has uncommitted changes."""
    short = run([tools.git, "rev-parse", "--short", "HEAD"]).stdout.strip()
    full = run([tools.git, "rev-parse", "HEAD"]).stdout.strip()
    dirty = bool(run([tools.git, "status", "--porcelain"]).stdout.strip())
    return {"short": short, "commit": full, "dirty": dirty}


def image_id(tools: Tools, ref: str) -> str:
    """Docker image id (``sha256:...``); with the containerd store it is the index digest."""
    return run([tools.docker, "image", "inspect", "--format", "{{.Id}}", ref]).stdout.strip()


def step_images(tools: Tools, tag: str, commit: str) -> dict[str, Any]:
    # The commit time, not the wall clock: a rebuild of the same commit then hits the build
    # cache and gives the same image id, so "kind load" can be skipped on a re-run.
    build_date = run([tools.git, "log", "-1", "--format=%cI", commit]).stdout.strip()
    mlflow_ref, api_ref = f"{MLFLOW_IMAGE}:{tag}", f"{API_IMAGE}:{tag}"
    timings = {}
    started = time.perf_counter()
    run(
        [
            tools.docker,
            "build",
            *NO_ATTESTATIONS,
            "-t",
            mlflow_ref,
            str(REPO_ROOT / "docker" / "mlflow"),
        ],
        timeout=3600,
    )
    timings["mlflow_build_s"] = round(time.perf_counter() - started, 2)
    started = time.perf_counter()
    run(
        [
            tools.docker,
            "build",
            *NO_ATTESTATIONS,
            "-f",
            str(REPO_ROOT / "services" / "model-api" / "Dockerfile"),
            "-t",
            api_ref,
            "--build-arg",
            f"GIT_COMMIT={commit}",
            "--build-arg",
            f"BUILD_DATE={build_date}",
            "--build-arg",
            f"IMAGE_TAG={tag}",
            str(REPO_ROOT),
        ],
        timeout=3600,
    )
    timings["model_api_build_s"] = round(time.perf_counter() - started, 2)
    return {
        "images": {mlflow_ref: image_id(tools, mlflow_ref), api_ref: image_id(tools, api_ref)},
        **timings,
    }


def node_image_digests(tools: Tools) -> dict[str, str]:
    """``name -> digest`` of every image in the node's containerd (namespace k8s.io)."""
    listing = run(
        [tools.docker, "exec", NODE_CONTAINER, "ctr", "-n", "k8s.io", "images", "ls"]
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


def step_load(tools: Tools, tag: str) -> dict[str, Any]:
    loaded, kept = [], []
    on_node = node_image_digests(tools)
    for repo in (MLFLOW_IMAGE, API_IMAGE):
        ref = f"{repo}:{tag}"
        wanted = image_id(tools, ref)
        if on_node.get(f"docker.io/library/{ref}") == wanted:
            kept.append(ref)
            continue
        run([tools.kind, "load", "docker-image", ref, "--name", CLUSTER], timeout=1800)
        loaded.append(ref)
    # Give the API image a digest reference in containerd so pods can use repo@sha256:...
    digest = image_id(tools, f"{API_IMAGE}:{tag}")
    digest_ref = f"docker.io/library/{API_IMAGE}@{digest}"
    if digest_ref not in node_image_digests(tools):
        run(
            [
                tools.docker,
                "exec",
                NODE_CONTAINER,
                "ctr",
                "-n",
                "k8s.io",
                "images",
                "tag",
                f"docker.io/library/{API_IMAGE}:{tag}",
                digest_ref,
            ]
        )
    return {"loaded": loaded, "already_on_node": kept, "model_api_digest": digest}


def step_secrets(tools: Tools) -> dict[str, Any]:
    tools.kc("apply", "-f", str(CORE_DIR / "namespaces.yaml"))
    secrets = build_secrets(read_env_file(ENV_FILE))
    manifest = json.dumps({"apiVersion": "v1", "kind": "List", "items": secrets})
    tools.kc("apply", "-f", "-", input_text=manifest)
    return {"secrets": [s["metadata"]["name"] for s in secrets], "namespace": CORE_NS}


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
    tools.kc("-n", CORE_NS, "delete", "job", "create-buckets", "--ignore-not-found", "--wait")
    with tempfile.TemporaryDirectory(prefix="mlops-kind-overlay-") as tmp:
        overlay = Path(tmp)
        (overlay / "kustomization.yaml").write_text(
            overlay_kustomization(CORE_DIR, overlay, tag), encoding="utf-8"
        )
        applied = tools.kc("apply", "-k", str(overlay)).stdout.strip().splitlines()
    waits = {}
    for kind, name, timeout in (
        ("statefulset", "postgres", "300s"),
        ("statefulset", "seaweedfs", "300s"),
    ):
        started = time.perf_counter()
        tools.kc("-n", CORE_NS, "rollout", "status", f"{kind}/{name}", f"--timeout={timeout}")
        waits[name] = round(time.perf_counter() - started, 2)
    started = time.perf_counter()
    tools.kc(
        "-n", CORE_NS, "wait", "--for=condition=complete", "job/create-buckets", "--timeout=600s"
    )
    waits["create-buckets"] = round(time.perf_counter() - started, 2)
    started = time.perf_counter()
    tools.kc("-n", CORE_NS, "rollout", "status", "deployment/mlflow", "--timeout=600s")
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


def champion_version(tracking_uri: str = MLFLOW_HOST_URI) -> int | None:
    """Version number behind ``@champion``, or None if the alias (or the model) is missing."""
    os.environ.setdefault("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", "false")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    client = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)
    try:
        mv = client.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
    except MlflowException:
        return None
    return int(mv.version)


def mlops_cli() -> list[str]:
    """Command prefix of the ``mlops`` CLI of this environment."""
    found = shutil.which("mlops")
    return [found] if found else [find_tool("uv"), "run", "mlops"]


def step_seed(batch: str, stamp: str, retrain: bool, reference: Path | None) -> dict[str, Any]:
    existing = champion_version()
    if existing is not None and not retrain:
        return {"skipped": f"registry already has @{CHAMPION_ALIAS} = version {existing}"}
    env = host_mlflow_env()
    out = REPORT_DIR / f"train-{batch}-{stamp}.json"
    started = time.perf_counter()
    run(
        [*mlops_cli(), "training", "run", "--batch", batch, "--output", str(out)],
        env=env,
        timeout=7200,
    )
    train_s = round(time.perf_counter() - started, 2)
    summary = training_summary(json.loads(out.read_text(encoding="utf-8")))
    detail: dict[str, Any] = {"train_seconds": train_s, "training": summary, "output": out.name}
    version = summary["registered_version"]
    if version is None:
        raise StepError(
            f"training run {summary['run_id']} registered no version "
            f"(gate: {summary['gate_verdict']})"
        )
    if existing is None:
        started = time.perf_counter()
        boot = run(
            [*mlops_cli(), "registry", "bootstrap-champion", "--version", str(version)], env=env
        )
        detail["bootstrap_champion"] = json.loads(boot.stdout)
        detail["bootstrap_champion_seconds"] = round(time.perf_counter() - started, 2)
    if reference is not None:
        detail["reference_comparison"] = compare_with_reference(
            summary, json.loads(reference.read_text(encoding="utf-8"))
        )
    return detail


def step_deploy(
    tools: Tools, tag: str, version: int, digest: str | None, replicas: int
) -> dict[str, Any]:
    args = helm_args(
        image_tag_value=tag, model_version=version, image_digest=digest, replicas=replicas
    )
    started = time.perf_counter()
    run([tools.helm, *args], timeout=900)
    helm_s = round(time.perf_counter() - started, 2)
    status = json.loads(
        run(
            [
                tools.helm,
                "status",
                RELEASE,
                "-n",
                SERVING_NS,
                "--kube-context",
                CONTEXT,
                "-o",
                "json",
            ]
        ).stdout
    )
    return {
        "helm_seconds": helm_s,
        "revision": status.get("version"),
        "model_version": version,
        "image_digest": digest,
        "replicas": replicas,
    }


def step_smoke(version: int, stamp: str) -> dict[str, Any]:
    out = REPORT_DIR / f"smoke-{stamp}.json"
    run(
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
    )
    result = json.loads(out.read_text(encoding="utf-8"))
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
    p.add_argument("--skip-build", action="store_true", help="use the existing kind-<sha> images")
    p.add_argument(
        "--skip-train", action="store_true", help="never train; the registry must have @champion"
    )
    p.add_argument("--retrain", action="store_true", help="train even if @champion exists")
    p.add_argument("--skip-deploy", action="store_true", help="stop after seeding the registry")
    p.add_argument("--skip-smoke", action="store_true", help="do not run the smoke test")
    p.add_argument("--batch", default="2023-12", help="training batch of the initial champion")
    p.add_argument("--replicas", type=int, default=1, help="model API replicas")
    p.add_argument("--no-digest", action="store_true", help="reference the API image by tag")
    p.add_argument("--reference", type=Path, help="host reference run JSON to compare with")
    p.add_argument("--tag", help="image tag (default kind-<short sha>)")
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
    started_at = datetime.now(UTC)
    stamp = utc_stamp(started_at)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    rec = Recorder()
    git = git_info(tools)
    tag = args.tag or image_tag(git["short"])
    state: dict[str, Any] = {"tag": tag}
    t0 = time.perf_counter()
    ok = False
    try:
        rec.run("preflight", lambda: step_preflight(tools))
        rec.run("cluster", lambda: step_cluster(tools))
        if args.skip_build:
            rec.skip("images", "--skip-build")
        else:
            rec.run("images", lambda: step_images(tools, tag, git["commit"]))
        load = rec.run("load", lambda: step_load(tools, tag))
        state["digest"] = None if args.no_digest else load["model_api_digest"]
        rec.run("secrets", lambda: step_secrets(tools))
        rec.run("core", lambda: step_core(tools, tag))
        if args.skip_train:
            rec.skip("seed", "--skip-train")
        else:
            rec.run("seed", lambda: step_seed(args.batch, stamp, args.retrain, args.reference))

        def resolve() -> dict[str, Any]:
            version = champion_version()
            if version is None:
                raise StepError(f"no @{CHAMPION_ALIAS} in the registry; run without --skip-train")
            state["version"] = version
            return {"champion_version": version}

        rec.run("resolve", resolve)
        if args.skip_deploy:
            rec.skip("deploy", "--skip-deploy")
            rec.skip("smoke", "--skip-deploy")
        else:
            rec.run(
                "deploy",
                lambda: step_deploy(tools, tag, state["version"], state["digest"], args.replicas),
            )
            if args.skip_smoke:
                rec.skip("smoke", "--skip-smoke")
            else:
                rec.run("smoke", lambda: step_smoke(state["version"], stamp))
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
