"""Argo CD: the Helm values, the Application of the model API and the chart version pin."""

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
KIND_VALUES = REPO / "deploy" / "kind" / "model-api-values.yaml"
REPO_URL = "https://github.com/DINIZ12/gitops-mlops-framework.git"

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
    return _yaml(ARGOCD / "model-api-application.yaml")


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
