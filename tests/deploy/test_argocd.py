"""Argo CD: the Helm values, the Applications in deploy/argocd/apps and the version pins."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
ARGOCD = REPO / "deploy" / "argocd"
APPS = ARGOCD / "apps"
KIND = REPO / "deploy" / "kind"
KIND_VALUES = KIND / "model-api-values.yaml"
REPO_URL = "https://github.com/DINIZ12/gitops-mlops-framework.git"
#: Applications of the work package: name -> (destination namespace, chart, exact version or
#: None for a path in this repository). Order = the order of the bootstrap (D3).
EXPECTED_APPS = {
    "metrics-server": ("kube-system", "metrics-server", "3.14.0"),
    "kube-prometheus-stack": ("monitoring", "kube-prometheus-stack", "94.4.0"),
    "pushgateway": ("monitoring", "prometheus-pushgateway", "3.11.2"),
    "airflow": ("mlops-core", "airflow", "1.22.0"),
    "mailpit": ("monitoring", None, None),
    "monitoring-config": ("monitoring", None, None),
    "argo-rollouts": ("argo-rollouts", "argo-rollouts", "2.43.12"),
    "model-api": ("serving", None, None),
}

#: Bounds of the work package: sum of the limits of all Argo CD pods.
MAX_CPU_CORES = 2.0
MAX_MEMORY_MIB = 2048.0


def _yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _load_script(name: str) -> ModuleType:
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_argocd_{name}", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def app() -> dict[str, Any]:
    return _yaml(APPS / "model-api.yaml")


@pytest.fixture(scope="module")
def apps() -> dict[str, dict[str, Any]]:
    return {p.stem: _yaml(p) for p in sorted(APPS.glob("*.yaml"))}


def _sources(doc: dict[str, Any]) -> list[dict[str, Any]]:
    spec = doc["spec"]
    return spec["sources"] if "sources" in spec else [spec["source"]]


@pytest.fixture(scope="module")
def values() -> dict[str, Any]:
    return _yaml(ARGOCD / "values.yaml")


def cpu_cores(quantity: str | int | float) -> float:
    text = str(quantity)
    return float(text[:-1]) / 1000 if text.endswith("m") else float(text)


def memory_mib(quantity: str) -> float:
    match = re.fullmatch(r"([0-9.]+)(Mi|Gi|Ki)", str(quantity))
    assert match, f"unexpected memory quantity {quantity!r}"
    return float(match[1]) * {"Ki": 1 / 1024, "Mi": 1.0, "Gi": 1024.0}[match[2]]


# --------------------------------------------------------------------------- Application
def test_application_tracks_the_real_repository(app: dict[str, Any]) -> None:
    assert app["apiVersion"] == "argoproj.io/v1alpha1"
    assert app["kind"] == "Application"
    assert app["metadata"]["namespace"] == "argocd"
    src = app["spec"]["source"]
    assert src["repoURL"] == REPO_URL
    assert src["targetRevision"] == "main"  # --revision changes only the applied object
    assert src["path"] == "deploy/charts/model-api"
    assert (REPO / src["path"] / "Chart.yaml").is_file()
    assert src["helm"]["releaseName"] == "model-api"
    assert app["spec"]["destination"] == {
        "server": "https://kubernetes.default.svc",
        "namespace": "serving",
    }
    assert "CreateNamespace=false" in app["spec"]["syncPolicy"]["syncOptions"]


def test_application_uses_only_the_kind_values_file(app: dict[str, Any]) -> None:
    helm = app["spec"]["source"]["helm"]
    assert "valuesObject" not in helm
    assert "values" not in helm
    assert "parameters" not in helm  # overrides are for drills and tests, never in Git
    (values_file,) = helm["valueFiles"]
    resolved = (REPO / app["spec"]["source"]["path"] / values_file).resolve()
    assert resolved == KIND_VALUES.resolve()
    assert resolved.is_file()
    smoke = _load_script("cluster_smoke")
    assert smoke.values_file_path(app["spec"]["source"]) == "deploy/kind/model-api-values.yaml"


def test_application_syncs_automatically_with_prune_and_self_heal(app: dict[str, Any]) -> None:
    automated = app["spec"]["syncPolicy"]["automated"]
    assert automated["prune"] is True
    assert automated["selfHeal"] is True


def test_kind_values_pin_an_integer_model_version_and_a_digest() -> None:
    kind = _yaml(KIND_VALUES)
    version = kind["model"]["version"]
    assert type(version) is int  # not a string, not a bool
    assert version >= 1
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", kind["image"]["digest"])
    assert kind["image"]["repository"].startswith("ghcr.io/")


# --------------------------------------------------------------------------- all Applications
def test_one_application_file_per_app_and_nothing_else(apps: dict[str, dict[str, Any]]) -> None:
    assert set(apps) == set(EXPECTED_APPS)
    assert not (ARGOCD / "model-api-application.yaml").exists()  # moved to apps/model-api.yaml
    for name, doc in apps.items():
        assert doc["kind"] == "Application", name
        assert doc["metadata"]["name"] == name
        assert doc["metadata"]["namespace"] == "argocd"
        assert doc["spec"]["project"] == "default"
        assert "resources-finalizer.argocd.argoproj.io" in doc["metadata"]["finalizers"]


def test_bootstrap_and_smoke_agree_on_the_order() -> None:
    boot, smoke = _load_script("cluster_bootstrap"), _load_script("cluster_smoke")
    assert boot.PLATFORM_APPS == smoke.PLATFORM_APPS
    assert (*boot.PLATFORM_APPS, "model-api") == tuple(EXPECTED_APPS)
    assert boot.REPO_URL == REPO_URL
    assert boot.APPLICATION_FILE == APPS / "model-api.yaml"


@pytest.mark.parametrize("name", list(EXPECTED_APPS))
def test_application_tracks_main_and_pins_charts(
    apps: dict[str, dict[str, Any]], name: str
) -> None:
    doc = apps[name]
    namespace, chart, version = EXPECTED_APPS[name]
    assert doc["spec"]["destination"] == {
        "server": "https://kubernetes.default.svc",
        "namespace": namespace,
    }
    sync = doc["spec"]["syncPolicy"]
    assert sync["automated"] == {"prune": True, "selfHeal": True}
    assert "CreateNamespace=false" in sync["syncOptions"]  # namespaces come from deploy/core
    sources = _sources(doc)
    own = [s for s in sources if s["repoURL"] == REPO_URL]
    assert own, "every Application reads something from this repository"
    assert {s["targetRevision"] for s in own} == {"main"}  # --revision changes the object only
    charts = [s for s in sources if s.get("chart")]
    if chart is None:
        assert not charts
        (src,) = sources
        assert (REPO / src["path"]).is_dir()
        return
    (src,) = charts
    assert src["chart"] == chart
    assert src["targetRevision"] == version  # an exact version, never a range
    assert src["repoURL"].startswith("https://")
    (ref,) = [s for s in own if "ref" in s]
    assert ref["ref"] == "values"
    assert set(ref) == {"repoURL", "targetRevision", "ref"}
    helm = src["helm"]
    assert helm["releaseName"]
    assert not {"values", "valuesObject"} & set(helm)
    # the only Helm parameters in Git: git-sync of Airflow follows the Application's revision
    params = {p["name"]: p["value"] for p in helm.get("parameters", [])}
    boot = _load_script("cluster_bootstrap")
    assert set(params) <= set(boot.REVISION_PARAMETERS)
    assert set(params.values()) <= {"main"}
    (values_file,) = helm["valueFiles"]
    assert values_file == f"$values/deploy/kind/{name}-values.yaml"
    assert (KIND / f"{name}-values.yaml").is_file()


def test_kube_prometheus_stack_uses_server_side_apply(apps: dict[str, dict[str, Any]]) -> None:
    options = apps["kube-prometheus-stack"]["spec"]["syncPolicy"]["syncOptions"]
    assert "ServerSideApply=true" in options  # the operator CRDs exceed the annotation limit


def test_argo_rollouts_installs_its_crds_server_side(apps: dict[str, dict[str, Any]]) -> None:
    options = apps["argo-rollouts"]["spec"]["syncPolicy"]["syncOptions"]
    assert "ServerSideApply=true" in options  # the Rollout CRD exceeds the annotation limit
    values = _yaml(KIND / "argo-rollouts-values.yaml")
    assert values["installCRDs"] is True
    controller = values["controller"]
    assert controller["replicas"] == 1
    assert set(controller["resources"]) == {"requests", "limits"}
    assert controller["metrics"]["enabled"] is True
    assert controller["metrics"]["serviceMonitor"]["enabled"] is True
    assert values["dashboard"]["enabled"] is False
    pod = values["podSecurityContext"]
    assert pod["runAsNonRoot"] is True
    assert pod["seccompProfile"]["type"] == "RuntimeDefault"
    ns = [
        d
        for d in yaml.safe_load_all((REPO / "deploy" / "core" / "namespaces.yaml").read_text())
        if d and d["metadata"]["name"] == "argo-rollouts"
    ]
    (namespace,) = ns
    assert namespace["metadata"]["labels"]["pod-security.kubernetes.io/enforce"] == "restricted"


def test_mailpit_and_monitoring_config_sources(apps: dict[str, dict[str, Any]]) -> None:
    mail = apps["mailpit"]["spec"]["source"]
    assert mail["path"] == "deploy/charts/mailpit"
    (values_file,) = mail["helm"]["valueFiles"]
    assert (REPO / mail["path"] / values_file).resolve() == (KIND / "mailpit-values.yaml").resolve()
    config = apps["monitoring-config"]["spec"]["source"]
    assert config["path"] == "monitoring"
    assert (REPO / "monitoring" / "kustomization.yaml").is_file()


# --------------------------------------------------------------------------- Argo CD values
def test_argocd_components(values: dict[str, Any]) -> None:
    assert values["dex"]["enabled"] is False
    assert values["notifications"]["enabled"] is False
    assert values["applicationSet"]["replicas"] == 0
    assert values["configs"]["params"]["server.insecure"] is True
    assert values["configs"]["cm"]["timeout.reconciliation"] == "60s"
    service = values["server"]["service"]
    assert service["type"] == "NodePort"
    assert service["nodePortHttp"] == 30880


def _containers(values: dict[str, Any]) -> dict[str, tuple[dict[str, Any], int]]:
    """``name -> (resources, pod count)`` of every Argo CD container this install can run."""
    return {
        "controller": (values["controller"]["resources"], 1),
        "repoServer": (values["repoServer"]["resources"], 1),
        "repoServer.copyutil": (values["repoServer"]["copyutil"]["resources"], 1),
        "server": (values["server"]["resources"], 1),
        "redis": (values["redis"]["resources"], 1),
        "redisSecretInit": (values["redisSecretInit"]["resources"], 1),
        "applicationSet": (values["applicationSet"]["resources"], 1),
    }


def test_every_argocd_container_has_requests_and_limits(values: dict[str, Any]) -> None:
    for name, (res, _) in _containers(values).items():
        assert set(res.get("requests", {})) == {"cpu", "memory"}, name
        assert set(res.get("limits", {})) == {"cpu", "memory"}, name
        assert cpu_cores(res["requests"]["cpu"]) <= cpu_cores(res["limits"]["cpu"]), name
        assert memory_mib(res["requests"]["memory"]) <= memory_mib(res["limits"]["memory"]), name


def test_argocd_limits_stay_inside_the_bounds(values: dict[str, Any]) -> None:
    """Counted conservatively: init container, hook Job and the 0-replica controller too."""
    containers = _containers(values).values()
    cpu = sum(cpu_cores(res["limits"]["cpu"]) * n for res, n in containers)
    mem = sum(memory_mib(res["limits"]["memory"]) * n for res, n in containers)
    assert cpu <= MAX_CPU_CORES, cpu
    assert mem <= MAX_MEMORY_MIB, mem


# --------------------------------------------------------------------------- version pin
VERSION_MENTION = re.compile(
    r"(?:argo-cd\S*\s+--version\s+|argo-cd[- ]|ARGOCD_CHART_VERSION = \")(\d+\.\d+\.\d+)"
)


def test_argocd_chart_version_is_one_constant() -> None:
    boot = _load_script("cluster_bootstrap")
    pinned = boot.ARGOCD_CHART_VERSION
    assert re.fullmatch(r"\d+\.\d+\.\d+", pinned)
    args = boot.argocd_helm_args()
    assert args[args.index("--version") + 1] == pinned
    for path in (
        REPO / "scripts" / "cluster_bootstrap.py",
        ARGOCD / "values.yaml",
        REPO / "docs" / "cluster.md",
    ):
        found = VERSION_MENTION.findall(path.read_text(encoding="utf-8"))
        assert found, f"{path.name} does not name the Argo CD chart version"
        assert set(found) == {pinned}, (path.name, found)
