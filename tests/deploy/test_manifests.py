"""Structure of the kind config, the core kustomization and the Argo CD application."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
DEPLOY = REPO / "deploy"


def _load_all(path: Path) -> list[dict[str, Any]]:
    return [d for d in yaml.safe_load_all(path.read_text(encoding="utf-8")) if d]


@pytest.fixture(scope="module")
def core() -> list[dict[str, Any]]:
    """``kubectl kustomize deploy/core`` (rendered offline, no cluster needed)."""
    kubectl = shutil.which("kubectl")
    if kubectl is None:
        pytest.skip("kubectl is not installed")
    proc = subprocess.run(
        [kubectl, "kustomize", str(DEPLOY / "core")], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    return [d for d in yaml.safe_load_all(proc.stdout) if d]


def _workloads(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [d for d in docs if d["kind"] in {"Deployment", "StatefulSet", "Job"}]


def _pod_spec(doc: dict[str, Any]) -> dict[str, Any]:
    return doc["spec"]["template"]["spec"]


def test_kind_config_pins_node_image_and_loopback_ports() -> None:
    (cfg,) = _load_all(DEPLOY / "kind" / "cluster.yaml")
    assert cfg["name"] == "mlops"
    (node,) = cfg["nodes"]
    assert node["role"] == "control-plane"
    assert "@sha256:" in node["image"]
    assert node["image"].startswith("kindest/node:v1.37.0@")
    mappings = {m["hostPort"]: m for m in node["extraPortMappings"]}
    assert set(mappings) == {15000, 18333, 18000}
    assert {m["listenAddress"] for m in mappings.values()} == {"127.0.0.1"}
    assert not {5000, 8000, 8080, 8333, 15432} & set(mappings)  # Compose ports stay free


def test_namespaces_and_pod_security_labels(core: list[dict[str, Any]]) -> None:
    ns = {d["metadata"]["name"]: d["metadata"]["labels"] for d in core if d["kind"] == "Namespace"}
    assert set(ns) == {"mlops-core", "serving", "monitoring", "argocd"}
    assert ns["serving"]["pod-security.kubernetes.io/enforce"] == "restricted"
    assert ns["monitoring"]["mlops-framework/reserved-for"] == "next-milestone"
    assert ns["argocd"]["mlops-framework/reserved-for"] == "next-milestone"


def test_core_objects_live_in_mlops_core(core: list[dict[str, Any]]) -> None:
    namespaced = [d for d in core if d["kind"] != "Namespace"]
    assert {d["metadata"]["namespace"] for d in namespaced} == {"mlops-core"}
    kinds = {(d["kind"], d["metadata"]["name"]) for d in namespaced}
    assert {
        ("StatefulSet", "postgres"),
        ("StatefulSet", "seaweedfs"),
        ("Deployment", "mlflow"),
        ("Job", "create-buckets"),
    } <= kinds


def test_every_container_has_requests_and_limits(core: list[dict[str, Any]]) -> None:
    for doc in _workloads(core):
        spec = _pod_spec(doc)
        for c in spec["containers"] + spec.get("initContainers", []):
            res = c["resources"]
            assert set(res["requests"]) == {"cpu", "memory"}, doc["metadata"]["name"]
            assert set(res["limits"]) == {"cpu", "memory"}, doc["metadata"]["name"]


def test_stateful_services_use_volume_claims(core: list[dict[str, Any]]) -> None:
    for doc in core:
        if doc["kind"] == "StatefulSet":
            assert doc["spec"]["volumeClaimTemplates"], doc["metadata"]["name"]


def test_credentials_only_come_from_secrets(core: list[dict[str, Any]]) -> None:
    assert not [d for d in core if d["kind"] == "Secret"]
    for doc in _workloads(core):
        for c in _pod_spec(doc)["containers"]:
            for e in c.get("env", []):
                if any(w in e["name"] for w in ("PASSWORD", "SECRET", "ACCESS_KEY")):
                    assert "secretKeyRef" in e["valueFrom"], (doc["metadata"]["name"], e["name"])


def test_mlflow_matches_compose_settings(core: list[dict[str, Any]]) -> None:
    (dep,) = [d for d in core if d["kind"] == "Deployment" and d["metadata"]["name"] == "mlflow"]
    (c,) = _pod_spec(dep)["containers"]
    args = c["args"]
    assert "--workers=1" in args
    assert "--serve-artifacts" in args
    assert "--artifacts-destination=s3://mlflow-artifacts" in args
    env = {e["name"]: e.get("value") for e in c["env"]}
    assert env["MLFLOW_SERVER_ENABLE_JOB_EXECUTION"] == "false"
    (hosts,) = [a for a in args if a.startswith("--allowed-hosts=")]
    allowed = hosts.split("=", 1)[1].split(",")
    for host in ("127.0.0.1:*", "mlflow:*", "mlflow.mlops-core.svc.cluster.local:*"):
        assert host in allowed
    probe_host = c["readinessProbe"]["httpGet"]["httpHeaders"][0]["value"]
    assert probe_host in allowed


def test_published_node_ports_match_kind_mappings(core: list[dict[str, Any]]) -> None:
    (cfg,) = _load_all(DEPLOY / "kind" / "cluster.yaml")
    container_ports = {m["containerPort"] for m in cfg["nodes"][0]["extraPortMappings"]}
    node_ports = {
        p["nodePort"]
        for d in core
        if d["kind"] == "Service" and d["spec"].get("type") == "NodePort"
        for p in d["spec"]["ports"]
    }
    (values,) = _load_all(DEPLOY / "kind" / "model-api-values.yaml")
    assert node_ports | {values["service"]["nodePort"]} == container_ports


def test_env_example_has_only_fake_dev_values() -> None:
    lines = (DEPLOY / ".env.example").read_text(encoding="utf-8").splitlines()
    pairs = dict(ln.split("=", 1) for ln in lines if ln and not ln.startswith("#"))
    compose = (REPO / "compose" / ".env.example").read_text(encoding="utf-8").splitlines()
    compose_pairs = dict(ln.split("=", 1) for ln in compose if ln and not ln.startswith("#"))
    for key, value in pairs.items():
        if key in compose_pairs:
            assert value == compose_pairs[key], key
    assert "dev-only" in pairs["POSTGRES_SUPERUSER_PASSWORD"]


def test_argocd_application_structure() -> None:
    (app,) = _load_all(DEPLOY / "argocd" / "model-api-application.yaml")
    assert app["apiVersion"] == "argoproj.io/v1alpha1"
    assert app["kind"] == "Application"
    assert app["metadata"]["namespace"] == "argocd"
    src = app["spec"]["source"]
    assert "REPLACE-ME" in src["repoURL"]  # placeholder until the repository has a remote
    assert src["path"] == "deploy/charts/model-api"
    assert (REPO / src["path"] / "Chart.yaml").is_file()
    version = src["helm"]["valuesObject"]["model"]["version"]
    assert isinstance(version, int)
    assert version >= 1
    assert app["spec"]["destination"]["namespace"] == "serving"
