"""Structure of the kind config, the core kustomization and the published ports."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
DEPLOY = REPO / "deploy"
#: Buckets of brief 3.1 (created by the bucket Job, listed by the smoke check).
BRIEF_BUCKETS = {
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
}
#: Host port -> NodePort of brief D26 (existing four plus the four of M3).
HOST_PORTS = {
    15000: 30500,  # MLflow
    18333: 30833,  # object store
    18000: 30800,  # model API
    18080: 30880,  # Argo CD
    18081: 30881,  # Airflow API server and UI
    13000: 30300,  # Grafana
    19090: 30990,  # Prometheus
    18025: 30825,  # Mailpit
}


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
    assert {h: m["containerPort"] for h, m in mappings.items()} == HOST_PORTS
    assert len(node["extraPortMappings"]) == len(HOST_PORTS)
    assert {m["listenAddress"] for m in mappings.values()} == {"127.0.0.1"}
    assert {m["protocol"] for m in mappings.values()} == {"TCP"}
    assert not {5000, 8000, 8080, 8333, 15432} & set(mappings)  # Compose ports stay free


def test_namespaces_and_pod_security_labels(core: list[dict[str, Any]]) -> None:
    ns = {d["metadata"]["name"]: d["metadata"]["labels"] for d in core if d["kind"] == "Namespace"}
    assert set(ns) == {"mlops-core", "serving", "monitoring", "argocd", "argo-rollouts"}
    enforce = {name: labels["pod-security.kubernetes.io/enforce"] for name, labels in ns.items()}
    assert enforce == {
        "mlops-core": "baseline",  # upstream PostgreSQL and SeaweedFS images
        "serving": "restricted",
        "monitoring": "baseline",
        "argocd": "restricted",
        "argo-rollouts": "restricted",  # the controller pod meets "restricted"
    }
    # every namespace is in use now; none is "reserved" any more
    assert not [n for n, labels in ns.items() if "mlops-framework/reserved-for" in labels]


def test_core_objects_live_in_mlops_core(core: list[dict[str, Any]]) -> None:
    namespaced = [d for d in core if d["kind"] != "Namespace"]
    # the one exception: the read-only Role of the pipeline pods on the model API in serving
    elsewhere = [
        (d["kind"], d["metadata"]["namespace"], d["metadata"]["name"])
        for d in namespaced
        if d["metadata"]["namespace"] != "mlops-core"
    ]
    assert sorted(elsewhere) == [
        ("Role", "serving", "pipeline-rollout-reader"),
        ("RoleBinding", "serving", "pipeline-rollout-reader"),
    ]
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
        for volume in _pod_spec(doc).get("volumes", []):
            assert "configMap" not in volume or "s3" not in volume["name"], volume


def test_bucket_job_creates_the_buckets_of_the_brief(core: list[dict[str, Any]]) -> None:
    (job,) = [d for d in core if d["kind"] == "Job" and d["metadata"]["name"] == "create-buckets"]
    (c,) = _pod_spec(job)["containers"]
    env = {e["name"]: e.get("value") for e in c["env"]}
    buckets = env["MLOPS_BUCKETS"].split(",")
    assert set(buckets) == BRIEF_BUCKETS
    assert len(buckets) == len(BRIEF_BUCKETS)


def test_seaweedfs_reads_the_identity_file_from_a_secret(core: list[dict[str, Any]]) -> None:
    (sts,) = [
        d for d in core if d["kind"] == "StatefulSet" and d["metadata"]["name"] == "seaweedfs"
    ]
    spec = _pod_spec(sts)
    (c,) = spec["containers"]
    assert "-s3.config=/etc/seaweedfs/s3.json" in c["args"]
    mounts = {m["name"]: m for m in c["volumeMounts"]}
    assert mounts["s3-config"]["mountPath"] == "/etc/seaweedfs"
    assert mounts["s3-config"]["readOnly"] is True
    (volume,) = [v for v in spec["volumes"] if v["name"] == "s3-config"]
    assert volume["secret"]["secretName"] == "seaweedfs-s3-config"
    # the full-access identity still comes from the env of the Secret s3-credentials
    env = {
        e["name"]: e["valueFrom"]["secretKeyRef"]["name"]
        for e in c["env"]
        if "valueFrom" in e and "secretKeyRef" in e["valueFrom"]
    }
    assert env["AWS_ACCESS_KEY_ID"] == env["AWS_SECRET_ACCESS_KEY"] == "s3-credentials"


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
    """Every NodePort set anywhere in deploy/ has a host mapping, and every mapping a user."""
    (cfg,) = _load_all(DEPLOY / "kind" / "cluster.yaml")
    container_ports = {m["containerPort"] for m in cfg["nodes"][0]["extraPortMappings"]}
    node_ports = {
        p["nodePort"]
        for d in core
        if d["kind"] == "Service" and d["spec"].get("type") == "NodePort"
        for p in d["spec"]["ports"]
    }
    (values,) = _load_all(DEPLOY / "kind" / "model-api-values.yaml")
    (argocd,) = _load_all(DEPLOY / "argocd" / "values.yaml")
    (kps,) = _load_all(DEPLOY / "kind" / "kube-prometheus-stack-values.yaml")
    (mailpit,) = _load_all(DEPLOY / "kind" / "mailpit-values.yaml")
    (airflow,) = _load_all(DEPLOY / "kind" / "airflow-values.yaml")
    published = {
        airflow["apiServer"]["service"]["ports"][0]["nodePort"],
        values["service"]["nodePort"],
        argocd["server"]["service"]["nodePortHttp"],
        kps["prometheus"]["service"]["nodePort"],
        kps["grafana"]["service"]["nodePort"],
        mailpit["web"]["nodePort"],
    }
    assert kps["prometheus"]["service"]["type"] == kps["grafana"]["service"]["type"] == "NodePort"
    assert kps["alertmanager"]["service"]["type"] == "ClusterIP"  # no host port
    assert node_ports | published == container_ports
    assert HOST_PORTS[18081] in published


def test_env_example_has_only_fake_dev_values() -> None:
    lines = (DEPLOY / ".env.example").read_text(encoding="utf-8").splitlines()
    pairs = dict(ln.split("=", 1) for ln in lines if ln and not ln.startswith("#"))
    compose = (REPO / "compose" / ".env.example").read_text(encoding="utf-8").splitlines()
    compose_pairs = dict(ln.split("=", 1) for ln in compose if ln and not ln.startswith("#"))
    for key, value in pairs.items():
        if key in compose_pairs:
            assert value == compose_pairs[key], key
    assert "dev-only" in pairs["POSTGRES_SUPERUSER_PASSWORD"]
