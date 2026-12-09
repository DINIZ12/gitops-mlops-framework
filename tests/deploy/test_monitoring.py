"""Monitoring stack of the kind cluster: values files, the Mailpit chart and monitoring/.

Offline (no cluster): YAML and JSON parse, every rule file is a valid PrometheusRule with
severity, summary and description, every dashboard has a title and a unique uid, the values
files set what the work package requires. ``test_promtool_rules`` (integration: needs Docker)
runs ``promtool test rules`` of the pinned Prometheus image on monitoring/tests/.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
KIND = REPO / "deploy" / "kind"
MONITORING = REPO / "monitoring"
MAILPIT_CHART = REPO / "deploy" / "charts" / "mailpit"
#: Prometheus of kube-prometheus-stack 94.4.0 (prometheus.prometheusSpec.image), by digest.
PROMETHEUS_IMAGE = (
    "quay.io/prometheus/prometheus:v3.16.0-distroless"
    "@sha256:9764044e09eb2c9e1abdb12d0f0188d4efb7384b0262d3c080f0fc59045c89ba"
)
EXPECTED_ALERTS = {
    "ModelApiDown",
    "ModelApiHighErrorRate",
    "ModelApiHighLatency",
    "ModelApiModelNotLoaded",
    "PredictionLogUploadFailing",
    "PushgatewayDown",
    "MonitoringTargetDown",
    "AirflowDagRunFailed",
    "AirflowSchedulerDown",
    "ModelReleaseAborted",
    "ModelApiReplicasAtMaximum",
    "ModelInputDriftSignificant",
}


def _yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _resources_ok(res: dict[str, Any]) -> bool:
    return set(res.get("requests", {})) == {"cpu", "memory"} and set(res.get("limits", {})) == {
        "cpu",
        "memory",
    }


# --------------------------------------------------------------------------- monitoring/
def _rule_files() -> list[Path]:
    return sorted((MONITORING / "rules").glob("*.yaml"))


def _targets() -> list[Path]:
    return sorted((MONITORING / "targets").glob("*.yaml"))


def _dashboards() -> list[Path]:
    return sorted((MONITORING / "dashboards").glob("*.json"))


def test_every_rule_file_is_a_prometheus_rule() -> None:
    assert _rule_files()
    alerts: list[str] = []
    for path in _rule_files():
        doc = _yaml(path)
        assert doc["apiVersion"] == "monitoring.coreos.com/v1", path.name
        assert doc["kind"] == "PrometheusRule", path.name
        assert re.fullmatch(r"[a-z0-9-]+", doc["metadata"]["name"]), path.name
        assert "namespace" not in doc["metadata"]  # set by the kustomization
        assert set(doc) == {"apiVersion", "kind", "metadata", "spec"}
        groups = doc["spec"]["groups"]
        assert groups, path.name
        for group in groups:
            assert set(group) <= {"name", "interval", "rules", "limit"}, group.get("name")
            for rule in group["rules"]:
                assert "alert" in rule, f"{path.name}: only alerting rules live here"
                assert set(rule) <= {"alert", "expr", "for", "labels", "annotations"}, rule
                assert rule["expr"].strip(), rule["alert"]
                assert rule["labels"]["severity"] in {"critical", "warning", "info"}
                assert rule["annotations"]["summary"].strip(), rule["alert"]
                assert rule["annotations"]["description"].strip(), rule["alert"]
                if "for" in rule:
                    assert re.fullmatch(r"\d+[smh]", rule["for"]), rule["alert"]
                alerts.append(rule["alert"])
    assert len(alerts) == len(set(alerts))
    assert set(alerts) == EXPECTED_ALERTS


def test_every_rule_file_has_a_promtool_test() -> None:
    for path in _rule_files():
        test = MONITORING / "tests" / f"{path.stem}.test.yaml"
        assert test.is_file(), test
        doc = _yaml(test)
        assert doc["rule_files"] == [f"{path.stem}.rules.yaml"]
        tested = {t["alertname"] for case in doc["tests"] for t in case["alert_rule_test"]}
        rules = {r["alert"] for g in _yaml(path)["spec"]["groups"] for r in g["rules"]}
        assert tested == rules, path.name


def test_every_dashboard_has_a_title_and_a_unique_uid() -> None:
    assert _dashboards()
    uids = []
    for path in _dashboards():
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert doc["title"].strip(), path.name
        assert re.fullmatch(r"[a-z0-9-]{1,40}", doc["uid"]), path.name
        uids.append(doc["uid"])
        panels = [p for p in doc["panels"] if p["type"] != "row"]
        assert panels, path.name
        for panel in panels:
            assert panel["title"].strip()
            assert panel["datasource"] == {"type": "prometheus", "uid": "prometheus"}
            assert panel["targets"]
            assert all(t["expr"].strip() for t in panel["targets"])
    assert len(uids) == len(set(uids))
    assert {"mlops-model-api", "mlops-cluster-resources", "mlops-airflow"} <= set(uids)


def test_dashboards_use_no_metric_that_does_not_exist_yet() -> None:
    """The upload-failure counter arrives with another package: only the alert may name it."""
    for path in _dashboards():
        assert "prediction_log_upload_failures" not in path.read_text(encoding="utf-8")


def test_kustomization_deploys_every_rule_and_dashboard() -> None:
    kust = _yaml(MONITORING / "kustomization.yaml")
    assert kust["namespace"] == "monitoring"
    assert sorted(kust["resources"]) == sorted(
        [f"rules/{p.name}" for p in _rule_files()] + [f"targets/{p.name}" for p in _targets()]
    )
    files = [f for gen in kust["configMapGenerator"] for f in gen["files"]]
    assert sorted(files) == sorted(f"dashboards/{p.name}" for p in _dashboards())
    assert kust["generatorOptions"]["labels"] == {"grafana_dashboard": "1"}


def test_airflow_target_selects_the_statsd_service_of_the_chart() -> None:
    (path,) = _targets()
    doc = _yaml(path)
    assert doc["kind"] == "ServiceMonitor"
    assert doc["spec"]["namespaceSelector"] == {"matchNames": ["mlops-core"]}
    assert doc["spec"]["selector"]["matchLabels"] == {
        "tier": "airflow",
        "component": "statsd",
        "release": "airflow",
    }
    (endpoint,) = doc["spec"]["endpoints"]
    assert endpoint["port"] == "statsd-scrape"


@pytest.fixture(scope="module")
def rendered_monitoring() -> list[dict[str, Any]]:
    kubectl = shutil.which("kubectl")
    if kubectl is None:
        pytest.skip("kubectl is not installed")
    proc = subprocess.run(
        [kubectl, "kustomize", str(MONITORING)], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    return [d for d in yaml.safe_load_all(proc.stdout) if d]


def test_monitoring_renders_into_the_monitoring_namespace(
    rendered_monitoring: list[dict[str, Any]],
) -> None:
    kinds = sorted(d["kind"] for d in rendered_monitoring)
    assert kinds == sorted(
        ["PrometheusRule"] * len(_rule_files())
        + ["ServiceMonitor"] * len(_targets())
        + ["ConfigMap"] * len(_dashboards())
    )
    for doc in rendered_monitoring:
        assert doc["metadata"]["namespace"] == "monitoring"
        if doc["kind"] == "ConfigMap":
            assert doc["metadata"]["labels"]["grafana_dashboard"] == "1"
            (content,) = doc["data"].values()
            assert json.loads(content)["uid"]


@pytest.mark.integration
def test_promtool_rules(tmp_path: Path) -> None:
    """``promtool check rules`` and ``promtool test rules`` in the pinned Prometheus image."""
    docker = shutil.which("docker")
    if docker is None:
        pytest.skip("docker is not installed")
    names = []
    for path in _rule_files():
        spec = _yaml(path)["spec"]
        (tmp_path / f"{path.stem}.rules.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")
        shutil.copy(MONITORING / "tests" / f"{path.stem}.test.yaml", tmp_path)
        names.append(path.stem)
    base = [docker, "run", "--rm", "-v", f"{tmp_path}:/work", "-w", "/work"]
    base += ["--entrypoint", "/bin/promtool", PROMETHEUS_IMAGE]
    check = subprocess.run(
        [*base, "check", "rules", *(f"{n}.rules.yaml" for n in names)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert check.returncode == 0, check.stdout + check.stderr
    test = subprocess.run(
        [*base, "test", "rules", *(f"{n}.test.yaml" for n in names)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert test.returncode == 0, test.stdout + test.stderr
    assert test.stdout.count("SUCCESS") == len(names)


# --------------------------------------------------------------------------- values files
@pytest.fixture(scope="module")
def kps() -> dict[str, Any]:
    return _yaml(KIND / "kube-prometheus-stack-values.yaml")


def test_kps_scrapes_only_what_is_needed(kps: dict[str, Any]) -> None:
    for off in (
        "nodeExporter",
        "kubeEtcd",
        "kubeControllerManager",
        "kubeScheduler",
        "kubeProxy",
        "coreDns",
        "kubeDns",
        "kubeApiServer",
    ):
        assert kps[off]["enabled"] is False, off
    assert kps["kubelet"]["enabled"] is True
    assert kps["kubelet"]["serviceMonitor"]["cAdvisor"] is True  # pod CPU and memory
    assert kps["kubeStateMetrics"]["enabled"] is True
    assert kps["defaultRules"]["create"] is False
    assert kps["grafana"]["defaultDashboardsEnabled"] is False


def test_kps_prometheus_settings(kps: dict[str, Any]) -> None:
    spec = kps["prometheus"]["prometheusSpec"]
    assert spec["replicas"] == 1
    assert spec["retention"] == "15d"
    assert spec["retentionSize"] == "2GB"
    claim = spec["storageSpec"]["volumeClaimTemplate"]["spec"]
    assert claim["resources"]["requests"]["storage"] == "3Gi"
    for kind in ("serviceMonitor", "podMonitor", "rule", "probe", "scrapeConfig"):
        assert spec[f"{kind}SelectorNilUsesHelmValues"] is False, kind
    for kind in ("serviceMonitor", "podMonitor", "rule"):
        assert spec[f"{kind}NamespaceSelector"] == {}, kind  # every namespace
    assert kps["prometheus"]["service"]["nodePort"] == 30990


def test_kps_one_replica_and_limits_everywhere(kps: dict[str, Any]) -> None:
    assert kps["alertmanager"]["alertmanagerSpec"]["replicas"] == 1
    assert kps["grafana"]["replicas"] == 1
    assert kps["prometheusOperator"]["replicas"] == 1
    assert kps["kube-state-metrics"]["replicas"] == 1
    for name, res in {
        "prometheus": kps["prometheus"]["prometheusSpec"]["resources"],
        "alertmanager": kps["alertmanager"]["alertmanagerSpec"]["resources"],
        "operator": kps["prometheusOperator"]["resources"],
        "config-reloader": kps["prometheusOperator"]["prometheusConfigReloader"]["resources"],
        "grafana": kps["grafana"]["resources"],
        "grafana sidecars": kps["grafana"]["sidecar"]["resources"],
        "kube-state-metrics": kps["kube-state-metrics"]["resources"],
    }.items():
        assert _resources_ok(res), name
    assert kps["prometheusOperator"]["admissionWebhooks"]["enabled"] is False  # no hook Jobs
    assert kps["grafana"]["testFramework"]["enabled"] is False  # no Helm test pod


def test_kps_grafana_login(kps: dict[str, Any]) -> None:
    grafana = kps["grafana"]
    assert grafana["admin"] == {
        "existingSecret": "grafana-admin",
        "userKey": "admin-user",
        "passwordKey": "admin-password",
    }
    assert "adminPassword" not in grafana
    assert grafana["grafana.ini"]["auth.anonymous"]["enabled"] is False
    assert grafana["service"] == {"type": "NodePort", "nodePort": 30300}
    sidecar = grafana["sidecar"]["dashboards"]
    assert (sidecar["label"], sidecar["labelValue"]) == ("grafana_dashboard", "1")


def test_kps_alertmanager_mails_everything_to_mailpit(kps: dict[str, Any]) -> None:
    config = kps["alertmanager"]["config"]
    assert config["global"]["smtp_smarthost"] == "mailpit.monitoring.svc:1025"
    assert config["global"]["smtp_from"] == "alertmanager@mlops.local"
    assert config["global"]["smtp_require_tls"] is False
    assert not [k for k in config["global"] if k.startswith("smtp_auth")]
    route = config["route"]
    assert route["routes"] == []
    assert config["inhibit_rules"] == []
    assert (route["group_wait"], route["group_interval"], route["repeat_interval"]) == (
        "10s",
        "1m",
        "4h",
    )
    (receiver,) = config["receivers"]
    assert receiver["name"] == route["receiver"]
    (email,) = receiver["email_configs"]
    assert email == {"to": "operator@mlops.local", "send_resolved": True}


def test_pushgateway_values() -> None:
    values = _yaml(KIND / "pushgateway-values.yaml")
    assert values["fullnameOverride"] == "pushgateway"  # job "pushgateway" in the rules
    monitor = values["serviceMonitor"]
    assert monitor["enabled"] is True
    assert monitor["honorLabels"] is True  # pushed job and instance labels are kept
    assert _resources_ok(values["resources"])


def test_metrics_server_values() -> None:
    values = _yaml(KIND / "metrics-server-values.yaml")
    assert "--kubelet-insecure-tls" in values["args"]
    assert _resources_ok(values["resources"])


# --------------------------------------------------------------------------- Mailpit chart
def test_mailpit_image_pinned_by_tag_and_digest() -> None:
    values = _yaml(MAILPIT_CHART / "values.yaml")
    chart = _yaml(MAILPIT_CHART / "Chart.yaml")
    assert values["image"]["repository"] == "axllent/mailpit"
    assert values["image"]["tag"] == chart["appVersion"] == "v1.34.1"
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", values["image"]["digest"])
    assert values["maxMessages"] == 500
    assert _yaml(KIND / "mailpit-values.yaml")["web"]["nodePort"] == 30825


@pytest.fixture(scope="module")
def mailpit_docs() -> list[dict[str, Any]]:
    helm = shutil.which("helm") or str(Path.home() / ".local" / "bin" / "helm.exe")
    if not Path(helm).is_file() and shutil.which("helm") is None:
        pytest.skip("helm is not installed")
    proc = subprocess.run(
        [
            helm,
            "template",
            "mailpit",
            str(MAILPIT_CHART),
            "-n",
            "monitoring",
            "-f",
            str(KIND / "mailpit-values.yaml"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return [d for d in yaml.safe_load_all(proc.stdout) if d]


def test_mailpit_chart_renders_restricted_pod_and_services(
    mailpit_docs: list[dict[str, Any]],
) -> None:
    (dep,) = [d for d in mailpit_docs if d["kind"] == "Deployment"]
    pod = dep["spec"]["template"]["spec"]
    assert pod["securityContext"]["runAsNonRoot"] is True
    assert pod["securityContext"]["seccompProfile"] == {"type": "RuntimeDefault"}
    (c,) = pod["containers"]
    assert c["image"].startswith("axllent/mailpit:v1.34.1@sha256:")
    assert c["securityContext"]["readOnlyRootFilesystem"] is True
    assert c["securityContext"]["allowPrivilegeEscalation"] is False
    assert c["securityContext"]["capabilities"] == {"drop": ["ALL"]}
    assert _resources_ok(c["resources"])
    env = {e["name"]: e["value"] for e in c["env"]}
    assert env["MP_MAX_MESSAGES"] == "500"
    assert "MP_UI_AUTH_FILE" not in env  # no login (local SMTP sink)
    services = {d["metadata"]["name"]: d["spec"] for d in mailpit_docs if d["kind"] == "Service"}
    assert services["mailpit"]["type"] == "ClusterIP"
    assert {p["port"] for p in services["mailpit"]["ports"]} == {1025, 8025}
    (web,) = services["mailpit-web"]["ports"]
    assert (services["mailpit-web"]["type"], web["nodePort"], web["port"]) == (
        "NodePort",
        30825,
        8025,
    )
