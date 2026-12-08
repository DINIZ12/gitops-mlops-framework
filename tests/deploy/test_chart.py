"""Render the model-api Helm chart (``helm template``) and check what the cluster relies on."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
CHART = REPO / "deploy" / "charts" / "model-api"
KIND_VALUES = REPO / "deploy" / "kind" / "model-api-values.yaml"
DIGEST = "sha256:" + "ab" * 32


def _helm() -> str:
    found = shutil.which("helm")
    if found:
        return found
    local = Path.home() / ".local" / "bin" / "helm.exe"
    if local.is_file():
        return str(local)
    pytest.skip("helm is not installed")
    raise AssertionError  # unreachable


def render(*sets: str, values: Path | None = None, check: bool = True) -> Any:
    """``helm template`` with ``--set`` items; the parsed documents (or the failed process)."""
    cmd = [_helm(), "template", "model-api", str(CHART), "--namespace", "serving"]
    if values is not None:
        cmd += ["-f", str(values)]
    for item in sets:
        cmd += ["--set", item]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if not check:
        return proc
    assert proc.returncode == 0, proc.stderr
    return [d for d in yaml.safe_load_all(proc.stdout) if d]


def by_kind(docs: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    (doc,) = [d for d in docs if d["kind"] == kind]
    return doc


def container(docs: list[dict[str, Any]]) -> dict[str, Any]:
    (c,) = by_kind(docs, "Deployment")["spec"]["template"]["spec"]["containers"]
    return c


def env_of(c: dict[str, Any]) -> dict[str, str]:
    return {e["name"]: e.get("value") for e in c["env"]}


@pytest.fixture(scope="module")
def docs() -> list[dict[str, Any]]:
    return render("model.version=7", "image.tag=kind-abc1234")


def test_probes_target_health_and_ready(docs: list[dict[str, Any]]) -> None:
    c = container(docs)
    assert c["livenessProbe"]["httpGet"]["path"] == "/health"
    assert c["readinessProbe"]["httpGet"]["path"] == "/ready"
    startup = c["startupProbe"]
    assert startup["httpGet"]["path"] == "/ready"
    assert startup["periodSeconds"] * startup["failureThreshold"] >= 120  # model download budget


def test_resources_have_requests_and_limits(docs: list[dict[str, Any]]) -> None:
    res = container(docs)["resources"]
    for part in ("requests", "limits"):
        assert set(res[part]) == {"cpu", "memory"}


def test_security_context_is_restricted(docs: list[dict[str, Any]]) -> None:
    pod = by_kind(docs, "Deployment")["spec"]["template"]["spec"]
    assert pod["automountServiceAccountToken"] is False
    assert pod["securityContext"]["runAsNonRoot"] is True
    assert pod["securityContext"]["seccompProfile"]["type"] == "RuntimeDefault"
    sc = container(docs)["securityContext"]
    assert sc["allowPrivilegeEscalation"] is False
    assert sc["readOnlyRootFilesystem"] is True
    assert sc["capabilities"]["drop"] == ["ALL"]
    mounts = {m["mountPath"] for m in container(docs)["volumeMounts"]}
    assert "/tmp" in mounts  # writable scratch space on the read-only root
    volumes = {v["name"]: v for v in pod["volumes"]}
    assert all("emptyDir" in v for v in volumes.values())


def test_rolling_update_never_drops_below_desired(docs: list[dict[str, Any]]) -> None:
    strategy = by_kind(docs, "Deployment")["spec"]["strategy"]
    assert strategy["type"] == "RollingUpdate"
    assert strategy["rollingUpdate"]["maxUnavailable"] == 0
    assert container(docs)["lifecycle"]["preStop"]["sleep"]["seconds"] > 0


def test_model_version_is_a_number_in_env_and_labels(docs: list[dict[str, Any]]) -> None:
    env = env_of(container(docs))
    assert env["MODEL_VERSION"] == "7"
    assert env["MODEL_VERSION"].isdigit()
    assert env["MODEL_NAME"] == "nyc-green-duration"
    assert env["MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD"] == "false"
    labels = by_kind(docs, "Deployment")["spec"]["template"]["metadata"]["labels"]
    assert labels["mlops-framework/model-version"] == "7"


@pytest.mark.parametrize("value", ["champion", "latest", "0"])
def test_aliases_and_non_positive_versions_are_refused(value: str) -> None:
    proc = render(f"model.version={value}", check=False)
    assert proc.returncode != 0
    assert "version" in proc.stderr


def test_missing_model_version_is_refused() -> None:
    proc = render(check=False)
    assert proc.returncode != 0
    assert "model.version is required" in proc.stderr


def test_string_version_is_refused_by_the_schema() -> None:
    cmd = [_helm(), "template", "x", str(CHART), "--set-string", "model.version=3"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode != 0
    assert "want null or integer" in proc.stderr


def test_image_by_tag_and_by_digest() -> None:
    tagged = container(render("model.version=1", "image.tag=kind-abc1234"))
    assert tagged["image"] == "mlops-model-api:kind-abc1234"
    pinned = container(
        render("model.version=1", "image.tag=kind-abc1234", f"image.digest={DIGEST}")
    )
    assert pinned["image"] == f"mlops-model-api@{DIGEST}"
    default = container(render("model.version=1"))
    assert default["image"] == "mlops-model-api:0.2.0"  # chart appVersion


def test_malformed_digest_is_refused() -> None:
    proc = render("model.version=1", "image.digest=sha256:xyz", check=False)
    assert proc.returncode != 0


def test_kind_values_image_is_the_release_pointer_or_unset() -> None:
    """The release workflow writes image.repository and image.digest into the kind values file.

    Whatever it writes must be a ghcr.io path and ``sha256:`` + 64 hex characters, and the chart
    must then reference the image by digest only.
    """
    image = yaml.safe_load(KIND_VALUES.read_text(encoding="utf-8")).get("image", {})
    digest = image.get("digest", "")
    if digest:
        assert re.fullmatch(r"sha256:[0-9a-f]{64}", digest), digest
        assert image["repository"].startswith("ghcr.io/"), image["repository"]
    elif "repository" in image:
        assert image["repository"].startswith("ghcr.io/"), image["repository"]
    rendered = container(render("model.version=1", values=KIND_VALUES))["image"]
    if digest:
        assert rendered == f"{image['repository']}@{digest}"
    else:
        assert "@" not in rendered


def test_service_is_cluster_ip_unless_a_node_port_is_given(docs: list[dict[str, Any]]) -> None:
    assert by_kind(docs, "Service")["spec"]["type"] == "ClusterIP"
    kind = render("model.version=1", values=KIND_VALUES)
    svc = by_kind(kind, "Service")["spec"]
    assert svc["type"] == "NodePort"
    assert svc["ports"][0]["nodePort"] == 30800
    env = env_of(container(kind))
    assert env["MLFLOW_TRACKING_URI"] == "http://mlflow.mlops-core.svc.cluster.local:5000"


def test_replicas_and_selector_match_pod_labels() -> None:
    dep = by_kind(render("model.version=1", "replicaCount=2"), "Deployment")
    assert dep["spec"]["replicas"] == 2
    selector = dep["spec"]["selector"]["matchLabels"]
    labels = dep["spec"]["template"]["metadata"]["labels"]
    assert selector.items() <= labels.items()


def test_service_monitor_is_off_by_default(docs: list[dict[str, Any]]) -> None:
    assert not [d for d in docs if d["kind"] == "ServiceMonitor"]


def test_kind_values_render_the_service_monitor() -> None:
    kind = render("model.version=1", values=KIND_VALUES)
    monitor = by_kind(kind, "ServiceMonitor")
    svc = by_kind(kind, "Service")
    assert "namespace" not in monitor["metadata"]  # like every template: the release namespace
    assert monitor["spec"]["selector"]["matchLabels"].items() <= svc["metadata"]["labels"].items()
    assert monitor["spec"]["namespaceSelector"] == {"matchNames": ["serving"]}
    assert "mlops-framework/model-version" in monitor["spec"]["podTargetLabels"]
    (endpoint,) = monitor["spec"]["endpoints"]
    assert endpoint["port"] in {p["name"] for p in svc["spec"]["ports"]}
    assert (endpoint["path"], endpoint["interval"]) == ("/metrics", "15s")
    assert endpoint["honorLabels"] is True  # keeps the app's "endpoint" label


def test_malformed_service_monitor_interval_is_refused() -> None:
    proc = render("model.version=1", "serviceMonitor.interval=soon", check=False)
    assert proc.returncode != 0
