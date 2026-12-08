"""Render the model-api Helm chart (``helm template``) and check what the cluster relies on:
the Rollout (canary with analysis), the autoscaler, the canary Service and the S3 prediction log."""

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


def by_name(docs: list[dict[str, Any]], kind: str, name: str) -> dict[str, Any]:
    (doc,) = [d for d in docs if d["kind"] == kind and d["metadata"]["name"] == name]
    return doc


def container(docs: list[dict[str, Any]]) -> dict[str, Any]:
    (c,) = by_kind(docs, "Rollout")["spec"]["template"]["spec"]["containers"]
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
    pod = by_kind(docs, "Rollout")["spec"]["template"]["spec"]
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


def test_canary_never_drops_below_desired(docs: list[dict[str, Any]]) -> None:
    rollout = by_kind(docs, "Rollout")
    assert rollout["apiVersion"] == "argoproj.io/v1alpha1"
    assert "workloadRef" not in rollout["spec"]  # the pod template lives in the Rollout
    canary = rollout["spec"]["strategy"]["canary"]
    assert canary["maxUnavailable"] == 0
    assert canary["maxSurge"] == 1
    assert "trafficRouting" not in canary  # basic canary: the share is the pod ratio
    assert container(docs)["lifecycle"]["preStop"]["sleep"]["seconds"] > 0
    assert rollout["spec"]["revisionHistoryLimit"] == 3
    assert rollout["spec"]["progressDeadlineSeconds"] == 300
    assert rollout["spec"]["progressDeadlineAbort"] is True


def test_canary_steps_analyse_every_weight(docs: list[dict[str, Any]]) -> None:
    steps = by_kind(docs, "Rollout")["spec"]["strategy"]["canary"]["steps"]
    names = []
    for step in steps:
        if "setWeight" in step:
            names.append(step["setWeight"])
        else:
            (template,) = step["analysis"]["templates"]
            names.append(template["templateName"])
            (arg,) = step["analysis"]["args"]
            assert arg == {"name": "canary-hash", "valueFrom": {"podTemplateHashValue": "Latest"}}
    pair = ["model-api-warmup", "model-api-readings"]  # warm-up first, then the readings
    assert names == [25, *pair, 50, *pair, 100, *pair]


def test_canary_metadata_and_service_select_only_new_pods(docs: list[dict[str, Any]]) -> None:
    canary = by_kind(docs, "Rollout")["spec"]["strategy"]["canary"]
    assert canary["canaryMetadata"]["labels"] == {"mlops-framework/track": "canary"}
    assert canary["stableMetadata"]["labels"] == {"mlops-framework/track": "stable"}
    main = by_name(docs, "Service", "model-api")
    svc = by_name(docs, "Service", "model-api-canary")
    assert svc["spec"]["type"] == "ClusterIP"
    assert svc["spec"]["selector"] == {
        **main["spec"]["selector"],
        "mlops-framework/track": "canary",
    }
    assert "mlops-framework/track" not in main["spec"]["selector"]  # main Service: every pod
    assert svc["metadata"]["labels"]["mlops-framework/service-role"] == "canary"


def test_warmup_job_is_restricted_and_uses_the_release_image() -> None:
    docs = render("model.version=1", f"image.digest={DIGEST}", "image.repository=ghcr.io/x/api")
    template = by_name(docs, "AnalysisTemplate", "model-api-warmup")
    (metric,) = template["spec"]["metrics"]
    job = metric["provider"]["job"]["spec"]
    assert job["backoffLimit"] == 0
    pod = job["template"]["spec"]
    assert pod["restartPolicy"] == "Never"
    assert pod["automountServiceAccountToken"] is False
    assert pod["securityContext"]["runAsNonRoot"] is True
    assert pod["securityContext"]["seccompProfile"]["type"] == "RuntimeDefault"
    (c,) = pod["containers"]
    assert c["image"] == f"ghcr.io/x/api@{DIGEST}"
    assert c["command"] == ["python", "-I", "/warmup/warmup.py"]
    sc = c["securityContext"]
    assert sc["allowPrivilegeEscalation"] is False
    assert sc["capabilities"]["drop"] == ["ALL"]
    assert sc["readOnlyRootFilesystem"] is True
    assert set(c["resources"]) == {"requests", "limits"}
    env = env_of(c)
    assert env["WARMUP_URL"] == "http://model-api-canary.serving.svc:8000/v1/predict"
    assert env["WARMUP_REQUESTS"] == "200"
    assert env["WARMUP_READY_TIMEOUT_SECONDS"] == "120"
    assert env["CANARY_HASH"] == "{{args.canary-hash}}"
    (volume,) = pod["volumes"]
    script = by_name(docs, "ConfigMap", volume["configMap"]["name"])["data"]["warmup.py"]
    assert script == (CHART / "files" / "warmup.py").read_text(encoding="utf-8").rstrip("\n")
    assert "X-Traffic-Class" in script
    assert "import requests" not in script  # standard library only


def test_readings_query_only_the_new_pods_and_fail_without_data(
    docs: list[dict[str, Any]],
) -> None:
    template = by_name(docs, "AnalysisTemplate", "model-api-readings")
    metrics = {m["name"]: m for m in template["spec"]["metrics"]}
    assert set(metrics) == {"error-rate", "p95-latency"}
    for m in metrics.values():
        assert (m["initialDelay"], m["interval"], m["count"]) == ("30s", "30s", 3)
        assert m["failureLimit"] == 0  # every reading must pass
        assert m["failureCondition"].startswith("len(result) == 0 ||")  # no data = failed
        assert m["successCondition"].startswith("len(result) > 0 &&")
        query = m["provider"]["prometheus"]["query"]
        assert 'rollouts_pod_template_hash="{{args.canary-hash}}"' in query
        assert 'endpoint="/v1/predict"' in query
        assert "[2m]" in query
        address = m["provider"]["prometheus"]["address"]
        assert address.startswith("http://kube-prometheus-stack-prometheus.monitoring")
    assert metrics["error-rate"]["successCondition"].endswith("result[0] < 0.01")
    assert 'status=~"5.."' in metrics["error-rate"]["provider"]["prometheus"]["query"]
    assert metrics["p95-latency"]["successCondition"].endswith("result[0] <= 0.1")
    assert "histogram_quantile(0.95" in metrics["p95-latency"]["provider"]["prometheus"]["query"]


def test_analysis_limits_are_values(tmp_path: Path) -> None:
    # --set turns 0.05 into a string (helm parses only integers), so a values file
    override = tmp_path / "limits.yaml"
    override.write_text(
        "canary:\n  weights: [10, 100]\n  analysis:\n    readings:\n"
        "      maxErrorRate: 0.05\n      count: 5\n",
        encoding="utf-8",
    )
    docs = render("model.version=1", values=override)
    metrics = by_name(docs, "AnalysisTemplate", "model-api-readings")["spec"]["metrics"]
    assert metrics[0]["successCondition"].endswith("< 0.05")
    assert {m["count"] for m in metrics} == {5}
    steps = by_kind(docs, "Rollout")["spec"]["strategy"]["canary"]["steps"]
    assert [s["setWeight"] for s in steps if "setWeight" in s] == [10, 100]


def test_analysis_can_be_switched_off() -> None:
    docs = render("model.version=1", "canary.analysis.enabled=false")
    assert not [d for d in docs if d["kind"] == "AnalysisTemplate"]
    assert [d["metadata"]["name"] for d in docs if d["kind"] == "Service"] == ["model-api"]
    steps = by_kind(docs, "Rollout")["spec"]["strategy"]["canary"]["steps"]
    assert all("setWeight" in s for s in steps)


def test_model_version_is_a_number_in_env_and_labels(docs: list[dict[str, Any]]) -> None:
    env = env_of(container(docs))
    assert env["MODEL_VERSION"] == "7"
    assert env["MODEL_VERSION"].isdigit()
    assert env["MODEL_NAME"] == "nyc-green-duration"
    assert env["MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD"] == "false"
    labels = by_kind(docs, "Rollout")["spec"]["template"]["metadata"]["labels"]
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
    assert by_name(docs, "Service", "model-api")["spec"]["type"] == "ClusterIP"
    kind = render("model.version=1", values=KIND_VALUES)
    svc = by_name(kind, "Service", "model-api")["spec"]
    assert svc["type"] == "NodePort"
    assert svc["ports"][0]["nodePort"] == 30800
    env = env_of(container(kind))
    assert env["MLFLOW_TRACKING_URI"] == "http://mlflow.mlops-core.svc.cluster.local:5000"


def test_replicas_and_selector_match_pod_labels() -> None:
    docs = render("model.version=1", "replicaCount=2")
    rollout = by_kind(docs, "Rollout")
    assert rollout["spec"]["replicas"] == 2
    assert not [d for d in docs if d["kind"] == "HorizontalPodAutoscaler"]
    selector = rollout["spec"]["selector"]["matchLabels"]
    labels = rollout["spec"]["template"]["metadata"]["labels"]
    assert selector.items() <= labels.items()


def test_autoscaler_owns_the_replica_count() -> None:
    docs = render("model.version=1", "autoscaling.enabled=true", "replicaCount=3")
    rollout = by_kind(docs, "Rollout")
    assert "replicas" not in rollout["spec"]  # no fixed count: Argo CD must not fight the HPA
    hpa = by_kind(docs, "HorizontalPodAutoscaler")
    assert hpa["apiVersion"] == "autoscaling/v2"
    assert hpa["spec"]["scaleTargetRef"] == {
        "apiVersion": "argoproj.io/v1alpha1",
        "kind": "Rollout",
        "name": "model-api",
    }
    assert (hpa["spec"]["minReplicas"], hpa["spec"]["maxReplicas"]) == (1, 4)
    (metric,) = hpa["spec"]["metrics"]
    assert metric["resource"]["name"] == "cpu"
    assert metric["resource"]["target"] == {"type": "Utilization", "averageUtilization": 70}
    assert "behavior" not in hpa["spec"]  # default behaviour


def test_kind_values_switch_on_autoscaling_and_the_s3_sink() -> None:
    kind = render("model.version=1", values=KIND_VALUES)
    assert "replicas" not in by_kind(kind, "Rollout")["spec"]
    assert by_kind(kind, "HorizontalPodAutoscaler")["spec"]["maxReplicas"] == 4
    c = container(kind)
    env = {e["name"]: e for e in c["env"]}
    assert env["PREDICTION_LOG_SINK"]["value"] == "s3"
    assert env["PREDICTION_LOG_S3_ENDPOINT_URL"]["value"] == (
        "http://seaweedfs.mlops-core.svc.cluster.local:8333"
    )
    assert env["PREDICTION_LOG_WRITER_ID"]["valueFrom"] == {
        "fieldRef": {"fieldPath": "metadata.name"}
    }
    for name, key in (
        ("AWS_ACCESS_KEY_ID", "AWS_ACCESS_KEY_ID"),
        ("AWS_SECRET_ACCESS_KEY", "AWS_SECRET_ACCESS_KEY"),
        ("PREDICTION_LOG_S3_REGION", "AWS_DEFAULT_REGION"),
    ):
        ref = env[name]["valueFrom"]["secretKeyRef"]
        assert ref == {"name": "predictions-writer", "key": key}
        assert "value" not in env[name]  # credentials only from the Secret


def test_s3_sink_needs_endpoint_and_secret() -> None:
    proc = render("model.version=1", "predictionLogSink=s3", check=False)
    assert proc.returncode != 0
    assert "predictionLogS3" in proc.stderr
    proc = render("model.version=1", "predictionLogSink=kafka", check=False)
    assert proc.returncode != 0
    plain = env_of(container(render("model.version=1")))
    assert plain["PREDICTION_LOG_SINK"] == "stdout"
    assert "AWS_ACCESS_KEY_ID" not in plain


def test_service_monitor_is_off_by_default(docs: list[dict[str, Any]]) -> None:
    assert not [d for d in docs if d["kind"] == "ServiceMonitor"]


def test_kind_values_render_the_service_monitor() -> None:
    kind = render("model.version=1", values=KIND_VALUES)
    monitor = by_kind(kind, "ServiceMonitor")
    svc = by_name(kind, "Service", "model-api")
    canary = by_name(kind, "Service", "model-api-canary")
    assert "namespace" not in monitor["metadata"]  # like every template: the release namespace
    assert monitor["spec"]["selector"]["matchLabels"].items() <= svc["metadata"]["labels"].items()
    # the canary Service is left out, so the new pods are not scraped twice
    (expr,) = monitor["spec"]["selector"]["matchExpressions"]
    assert expr == {"key": "mlops-framework/service-role", "operator": "DoesNotExist"}
    assert expr["key"] in canary["metadata"]["labels"]
    assert expr["key"] not in svc["metadata"]["labels"]
    assert "rollouts-pod-template-hash" in monitor["spec"]["podTargetLabels"]
    assert monitor["spec"]["namespaceSelector"] == {"matchNames": ["serving"]}
    assert "mlops-framework/model-version" in monitor["spec"]["podTargetLabels"]
    (endpoint,) = monitor["spec"]["endpoints"]
    assert endpoint["port"] in {p["name"] for p in svc["spec"]["ports"]}
    assert (endpoint["path"], endpoint["interval"]) == ("/metrics", "15s")
    assert endpoint["honorLabels"] is True  # keeps the app's "endpoint" label


def test_malformed_service_monitor_interval_is_refused() -> None:
    proc = render("model.version=1", "serviceMonitor.interval=soon", check=False)
    assert proc.returncode != 0
