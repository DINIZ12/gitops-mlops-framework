"""Pure helpers of scripts/cluster_bootstrap.py and scripts/cluster_smoke.py (offline)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[2]


def _load(name: str) -> ModuleType:
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_deploy_{name}", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def boot() -> ModuleType:
    return _load("cluster_bootstrap")


@pytest.fixture(scope="module")
def smoke() -> ModuleType:
    return _load("cluster_smoke")


# --------------------------------------------------------------------------- bootstrap
def test_env_example_builds_both_secrets(boot: ModuleType) -> None:
    env = boot.read_env_file(REPO / "deploy" / ".env.example")
    secrets = boot.build_secrets(env)
    names = {s["metadata"]["name"] for s in secrets}
    assert names == {"postgres-credentials", "s3-credentials"}
    for s in secrets:
        assert s["metadata"]["namespace"] == "mlops-core"
        assert set(s["stringData"]) == set(boot.SECRET_KEYS[s["metadata"]["name"]])


def test_missing_secret_value_is_an_error(boot: ModuleType) -> None:
    env = boot.read_env_file(REPO / "deploy" / ".env.example")
    env["S3_SECRET_ACCESS_KEY"] = ""
    with pytest.raises(boot.StepError, match="S3_SECRET_ACCESS_KEY"):
        boot.build_secrets(env)


def test_read_env_file_ignores_comments_and_quotes(boot: ModuleType, tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text("# c\n\nA=1\nB = 'two'\nnot a pair\n", encoding="utf-8")
    assert boot.read_env_file(path) == {"A": "1", "B": "two"}


def test_overlay_points_at_core_and_sets_tag(boot: ModuleType, tmp_path: Path) -> None:
    text = boot.overlay_kustomization(REPO / "deploy" / "core", tmp_path, "kind-abc1234")
    import yaml

    doc = yaml.safe_load(text)
    (base,) = doc["resources"]
    assert (tmp_path / base).resolve() == (REPO / "deploy" / "core").resolve()
    assert doc["images"] == [{"name": "mlops-mlflow", "newTag": "kind-abc1234"}]


def test_image_tag_and_stamp(boot: ModuleType) -> None:
    from datetime import UTC, datetime

    assert boot.image_tag("fcd185c") == "kind-fcd185c"
    assert boot.utc_stamp(datetime(2026, 11, 12, 20, 15, 0, tzinfo=UTC)) == "20261112T201500Z"


def test_parse_ctr_images(boot: ModuleType) -> None:
    listing = (
        "REF TYPE DIGEST SIZE PLATFORMS LABELS\n"
        "docker.io/library/mlops-mlflow:kind-x application/vnd.oci.image.index.v1+json "
        "sha256:aaa 233.2 MiB linux/amd64 -\n"
        "sha256:bbb application/vnd.oci.image.index.v1+json sha256:bbb 1 MiB linux/amd64 -\n"
    )
    parsed = boot.parse_ctr_images(listing)
    assert parsed["docker.io/library/mlops-mlflow:kind-x"] == "sha256:aaa"


def _run_summary(mae: float, sha: str) -> dict[str, object]:
    return {
        "batch": "2023-12",
        "seed": 42,
        "run_id": "r",
        "registered_version": "1",
        "gate": {"verdict": "pass"},
        "metrics": {"challenger": {"mae": mae, "rmse": 4.3}, "baseline": {"mae": 4.1}},
        "n_trees": {"a": 2996, "b": 2029},
        "booster_sha256": {"a": sha, "b": "b"},
        "cost": {"wall_time_s": 1.0},
    }


def test_training_summary_and_reference_comparison(boot: ModuleType) -> None:
    summary = boot.training_summary(_run_summary(2.5, "x"))
    assert summary["mae"] == {"challenger": 2.5, "baseline": 4.1}
    assert summary["registered_version"] == "1"
    same = boot.compare_with_reference(summary, _run_summary(2.5, "x"))
    assert same["identical_mae"] is True
    assert same["identical_booster"] is True
    other = boot.compare_with_reference(summary, _run_summary(2.6, "y"))
    assert other["identical_mae"] is False
    assert other["identical_booster"] is False


def test_recorder_times_steps_and_marks_skips(boot: ModuleType) -> None:
    ticks = iter([0.0, 1.5, 2.0, 2.25, 3.0, 4.0])
    rec = boot.Recorder(clock=lambda: next(ticks))
    rec.run("a", lambda: {"x": 1})
    rec.run("b", lambda: {"skipped": "exists"})
    with pytest.raises(ValueError, match="boom"):
        rec.run("c", lambda: (_ for _ in ()).throw(ValueError("boom")))
    rec.skip("d", "--flag")
    steps = rec.as_list()
    assert [(s["name"], s["status"], s["seconds"]) for s in steps] == [
        ("a", "ok", 1.5),
        ("b", "skipped", 0.25),
        ("c", "failed", 1.0),
        ("d", "skipped", 0.0),
    ]
    json.dumps(steps)


def test_parse_args_defaults(boot: ModuleType) -> None:
    args = boot.parse_args([])
    assert args.batch == "2023-12"
    assert args.revision == "main"
    assert args.test_helm_parameter == []
    assert not args.destroy
    assert boot.parse_args(["--destroy"]).destroy
    assert boot.parse_args(["--revision", "feat/x"]).revision == "feat/x"
    for gone in ("--replicas", "--no-digest"):  # served only the scripted helm deployment
        with pytest.raises(SystemExit):
            boot.parse_args([gone] + (["2"] if gone == "--replicas" else []))


def test_argocd_helm_args(boot: ModuleType) -> None:
    args = boot.argocd_helm_args()
    assert args[:4] == [
        "upgrade",
        "--install",
        "argocd",
        "oci://ghcr.io/argoproj/argo-helm/argo-cd",
    ]
    assert args[args.index("--version") + 1] == boot.ARGOCD_CHART_VERSION
    assert args[args.index("--namespace") + 1] == "argocd"
    assert args[args.index("--kube-context") + 1] == "kind-mlops"
    assert Path(args[args.index("-f") + 1]) == REPO / "deploy" / "argocd" / "values.yaml"
    assert "--wait" in args
    assert "--timeout" in args


def test_bootstrap_no_longer_builds_or_deploys_the_api(boot: ModuleType) -> None:
    """The API image comes from GHCR by digest and Argo CD deploys it: no helm, no kind load."""
    source = (REPO / "scripts" / "cluster_bootstrap.py").read_text(encoding="utf-8")
    assert "mlops-model-api" not in source
    assert "Dockerfile" not in source
    assert "charts" not in source  # no path to the model-api chart
    assert source.count('"upgrade"') == 1  # the Argo CD release only
    assert not hasattr(boot, "helm_args")
    assert not hasattr(boot, "step_deploy")


def test_application_manifest_sets_revision_and_test_parameters(boot: ModuleType) -> None:
    import yaml

    base = yaml.safe_load(
        (REPO / "deploy" / "argocd" / "model-api-application.yaml").read_text(encoding="utf-8")
    )
    doc = boot.application_manifest(base, "feat/x")
    assert doc["spec"]["source"]["targetRevision"] == "feat/x"
    assert "parameters" not in doc["spec"]["source"]["helm"]
    assert base["spec"]["source"]["targetRevision"] == "main"  # the input is not changed
    test = boot.application_manifest(base, "main", {"model.version": "1"})
    assert test["spec"]["source"]["helm"]["parameters"] == [{"name": "model.version", "value": "1"}]
    assert "parameters" not in base["spec"]["source"]["helm"]


def test_parse_parameters(boot: ModuleType) -> None:
    assert boot.parse_parameters(["model.version=1", "logLevel = DEBUG"]) == {
        "model.version": "1",
        "logLevel": "DEBUG",
    }
    for bad in ("model.version", "=1", "a="):
        with pytest.raises(boot.StepError):
            boot.parse_parameters([bad])


def test_registry_verdict(boot: ModuleType) -> None:
    with pytest.raises(boot.StepError, match="does not exist"):
        boot.registry_verdict(3, exists=False, champion=1)
    ok = boot.registry_verdict(1, exists=True, champion=1)
    assert ok["is_champion"] is True
    assert ok["warning"] is None
    warn = boot.registry_verdict(2, exists=True, champion=1)
    assert warn["is_champion"] is False
    assert "@champion is 1" in warn["warning"]
    assert "not set" in boot.registry_verdict(2, exists=True, champion=None)["warning"]


def test_champion_version_uses_version_by_alias(
    boot: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only "does not exist" means no champion; any other registry error propagates."""
    import mlops_framework.training.tracking as tracking

    monkeypatch.setattr(boot, "use_cluster_mlflow", lambda uri=None: None)
    monkeypatch.setattr(tracking, "version_by_alias", lambda name, alias: None)
    assert boot.champion_version() is None
    monkeypatch.setattr(
        tracking, "version_by_alias", lambda name, alias: type("MV", (), {"version": "4"})()
    )
    assert boot.champion_version() == 4

    def broken(name: str, alias: str) -> None:
        raise ConnectionError("registry down")

    monkeypatch.setattr(tracking, "version_by_alias", broken)
    with pytest.raises(ConnectionError):
        boot.champion_version()


def _fake_bootstrap(
    boot: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, argv: list[str]
) -> dict[str, object]:
    """Run main() with every step replaced by a recorder; return the written report."""
    calls: list[tuple[str, tuple[object, ...]]] = []

    class FakeTools:
        pass

    def step(name: str, result: dict[str, object] | None = None):  # type: ignore[no-untyped-def]
        def fn(*args: object, **kwargs: object) -> dict[str, object]:
            calls.append((name, args))
            return result or {}

        return fn

    monkeypatch.setattr(boot, "Tools", FakeTools)
    monkeypatch.setattr(boot, "REPORT_DIR", tmp_path)
    monkeypatch.setattr(boot, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(boot, "git_info", lambda tools: {"short": "abc1234", "commit": "c"})
    monkeypatch.setattr(boot, "load_smoke_module", lambda: object())
    for name in ("preflight", "cluster", "images", "secrets", "core", "seed"):
        monkeypatch.setattr(boot, f"step_{name}", step(name))
    monkeypatch.setattr(
        boot,
        "step_argocd",
        step(
            "argocd",
            {"chart_version": "10.20.2", "release": {"app_version": "v3.6.3"}, "ui": "u"},
        ),
    )
    app_result = {
        "target_revision": "x",
        "head_sha": "s",
        "sync_status": "Synced",
        "health_status": "Healthy",
        "synced_revision": "s",
        "seconds_applied_to_synced_healthy_ready": 1.0,
        "pod_images": ["i"],
        "model_version": 1,
        "model_version_source": "values file",
    }
    monkeypatch.setattr(boot, "step_application", step("application", app_result))
    monkeypatch.setattr(boot, "step_smoke", step("smoke"))
    assert boot.main(argv) == 0
    (report_path,) = tmp_path.glob("bootstrap-*.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["calls"] = calls
    return report


def test_bootstrap_step_order(
    boot: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    report = _fake_bootstrap(
        boot, monkeypatch, tmp_path, ["--revision", "feat/x", "--test-helm-parameter", "a=1"]
    )
    names = [s["name"] for s in report["steps"]]  # type: ignore[index]
    assert names == [
        "preflight",
        "cluster",
        "images",
        "secrets",
        "core",
        "seed",
        "argocd",
        "application",
        "smoke",
    ]
    (app_call,) = [args for name, args in report["calls"] if name == "application"]  # type: ignore[union-attr]
    assert app_call[2:] == ("feat/x", {"a": "1"})
    state = report["state"]
    assert state["argocd"] == {"chart_version": "10.20.2", "app_version": "v3.6.3", "ui": "u"}  # type: ignore[index]
    assert state["test_only_helm_parameters"] == {"a": "1"}  # type: ignore[index]
    assert state["application"]["sync_status"] == "Synced"  # type: ignore[index]


def test_skip_deploy_skips_argocd_and_the_application(
    boot: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    report = _fake_bootstrap(boot, monkeypatch, tmp_path, ["--skip-deploy"])
    status = {s["name"]: s["status"] for s in report["steps"]}  # type: ignore[index]
    assert status["argocd"] == status["application"] == status["smoke"] == "skipped"
    assert {name for name, _ in report["calls"]} == {  # type: ignore[union-attr]
        "preflight",
        "cluster",
        "images",
        "secrets",
        "core",
        "seed",
    }


# --------------------------------------------------------------------------- smoke
def test_summarise_probes_counts_and_windows(smoke: ModuleType) -> None:
    probe = smoke.Probe
    probes = [
        probe(0.0, True, 200, 10.0, "1"),
        probe(0.1, False, None, 5.0, None, "ConnectionError: refused"),
        probe(0.2, False, 503, 4.0),
        probe(0.3, True, 200, 30.0, "1"),
        probe(2.0, False, None, 2000.0, None, "ReadTimeout: x"),
    ]
    s = smoke.summarise_probes(probes)
    assert (s["sent"], s["ok"], s["failed"]) == (5, 2, 3)
    assert s["failure_windows"] == [
        {"start_s": 0.1, "end_s": 0.2, "count": 2},
        {"start_s": 2.0, "end_s": 2.0, "count": 1},
    ]
    assert s["errors"] == {"ConnectionError": 1, "503": 1, "ReadTimeout": 1}
    assert s["versions_served"] == ["1"]
    assert s["latency_ms"]["max"] == 30.0


def test_percentiles_empty_and_simple(smoke: ModuleType) -> None:
    assert smoke.percentiles([]) == {"p50": None, "p95": None, "max": None}
    assert smoke.percentiles([1, 2, 3, 4, 100]) == {"p50": 3, "p95": 100, "max": 100}


def test_parse_docker_stats(smoke: ModuleType) -> None:
    line = json.dumps({"MemUsage": "2.5GiB / 16.6GiB", "CPUPerc": "12.50%"})
    assert smoke.parse_docker_stats(line) == {"mem_mib": 2560.0, "cpu_pct": 12.5}
    assert smoke.parse_size("512MiB") == 512 * 1024**2
    with pytest.raises(ValueError, match="cannot parse"):
        smoke.parse_size("lots")


def test_crictl_stats_and_cpu_rates(smoke: ModuleType) -> None:
    def payload(cpu_ns: int) -> dict[str, object]:
        return {
            "stats": [
                {
                    "attributes": {
                        "id": "c1",
                        "labels": {
                            "io.kubernetes.pod.namespace": "serving",
                            "io.kubernetes.pod.name": "model-api-x",
                            "io.kubernetes.container.name": "model-api",
                        },
                    },
                    "cpu": {"usageCoreNanoSeconds": {"value": str(cpu_ns)}},
                    "memory": {"workingSetBytes": {"value": str(300 * 1024**2)}},
                }
            ]
        }

    first = smoke.parse_crictl_stats(payload(1_000_000_000))
    second = smoke.parse_crictl_stats(payload(1_500_000_000))
    assert first["c1"]["pod"] == "model-api-x"
    assert first["c1"]["mem_mib"] == 300.0
    assert smoke.cpu_rates(first, second, 2.0) == {"c1": 25.0}


def test_pod_ready_seconds(smoke: ModuleType) -> None:
    pod = {
        "metadata": {"creationTimestamp": "2026-11-12T18:00:00Z"},
        "status": {
            "conditions": [
                {"type": "Ready", "status": "True", "lastTransitionTime": "2026-11-12T18:00:41Z"}
            ]
        },
    }
    assert smoke.pod_ready_seconds(pod) == 41.0
    assert smoke.is_ready(pod)
    pod["metadata"]["deletionTimestamp"] = "2026-11-12T18:01:00Z"
    assert not smoke.is_ready(pod)
    assert smoke.pod_ready_seconds({"metadata": {"creationTimestamp": "x"}, "status": {}}) is None


def test_summarise_series(smoke: ModuleType) -> None:
    assert smoke.summarise_series([]) == {"mean": None, "peak": None, "samples": 0}
    assert smoke.summarise_series([1.0, 3.0]) == {"mean": 2.0, "peak": 3.0, "samples": 2}


def test_etcd_slow_requests(smoke: ModuleType) -> None:
    log = "\n".join(
        [
            '{"level":"warn","msg":"apply request took too long","took":"1.5s"}',
            '{"level":"warn","msg":"apply request took too long","took":"250.0ms"}',
            '{"level":"info","msg":"something else","took":"9s"}',
        ]
    )
    result = smoke.etcd_slow_requests(log)
    assert result["count"] == 2
    assert result["seconds"]["max"] == 1.5
    assert result["seconds"]["p50"] == 1.5


def test_smoke_cli(smoke: ModuleType) -> None:
    assert smoke.parse_args(["smoke"]).expect_version is None  # Git's model.version is checked
    assert smoke.parse_args(["smoke", "--expect-version", "3"]).expect_version == 3
    assert smoke.parse_args(["self-heal", "--replicas", "2"]).replicas == 2
    drift = smoke.parse_args(["gitops-drift"])
    assert (drift.delta, drift.limit) == (2, smoke.DRIFT_LIMIT_S)
    assert drift.limit > 0


# --------------------------------------------------------------------------- GitOps helpers
SHA = "a" * 40


def test_parse_ls_remote(smoke: ModuleType) -> None:
    out = (
        f"{'1' * 40}\trefs/heads/main\n"
        f"{'2' * 40}\trefs/heads/feat/gitops-argocd\n"
        f"{'3' * 40}\trefs/tags/v1\n"
        f"{'4' * 40}\trefs/tags/v1^{{}}\n"
    )
    assert smoke.parse_ls_remote(out, "main") == "1" * 40
    assert smoke.parse_ls_remote(out, "feat/gitops-argocd") == "2" * 40
    assert smoke.parse_ls_remote(out, "v1") == "4" * 40  # annotated tag -> its commit
    assert smoke.parse_ls_remote(out, "nope") is None
    assert smoke.parse_ls_remote("", SHA) == SHA


def test_github_raw_url(smoke: ModuleType) -> None:
    url = smoke.github_raw_url(
        "https://github.com/DINIZ12/gitops-mlops-framework.git", SHA, "deploy/kind/v.yaml"
    )
    assert url == (
        f"https://raw.githubusercontent.com/DINIZ12/gitops-mlops-framework/{SHA}/deploy/kind/v.yaml"
    )
    with pytest.raises(ValueError, match="GitHub"):
        smoke.github_raw_url("https://git.example.invalid/x/y.git", SHA, "a")
    with pytest.raises(ValueError, match="SHA"):
        smoke.github_raw_url("https://github.com/a/b", "main", "a")


def test_values_file_path(smoke: ModuleType) -> None:
    source = {"path": "deploy/charts/model-api", "helm": {"valueFiles": ["../../kind/v.yaml"]}}
    assert smoke.values_file_path(source) == "deploy/kind/v.yaml"
    with pytest.raises(ValueError, match="exactly one"):
        smoke.values_file_path({"path": "x", "helm": {"valueFiles": ["a", "b"]}})


def test_effective_model_version(smoke: ModuleType) -> None:
    values = {"model": {"version": 2}}
    assert smoke.effective_model_version(values, {}) == (2, "values file")
    assert smoke.effective_model_version(values, {"model.version": "5"}) == (
        5,
        "application helm parameter override",
    )
    assert smoke.effective_model_version({}, {}) == (None, "values file")
    for bad in (
        {"model": {"version": "2"}},
        {"model": {"version": True}},
        {"model": {"version": 0}},
    ):
        with pytest.raises(ValueError, match=r"model.version"):
            smoke.effective_model_version(bad, {})
    with pytest.raises(ValueError, match="version number"):
        smoke.effective_model_version({}, {"model.version": "champion"})


def test_expected_image(smoke: ModuleType) -> None:
    digest = "sha256:" + "ab" * 32
    values = {"image": {"repository": "ghcr.io/x/mlops-model-api", "digest": digest}}
    assert smoke.expected_image(values) == f"ghcr.io/x/mlops-model-api@{digest}"
    with pytest.raises(ValueError, match=r"image.digest"):
        smoke.expected_image({"image": {"repository": "r", "tag": "1"}})


def test_app_summary_and_sync_state(smoke: ModuleType) -> None:
    app = {
        "spec": {
            "source": {
                "repoURL": "u",
                "targetRevision": "main",
                "helm": {"parameters": [{"name": "model.version", "value": "1"}]},
            }
        },
        "status": {
            "sync": {
                "status": "Synced",
                "revision": SHA,
                "comparedTo": {"source": {"helm": {"parameters": []}}},
            },
            "health": {"status": "Healthy"},
            "operationState": {"phase": "Succeeded", "startedAt": "2026-12-07T10:00:00Z"},
        },
    }
    summary = smoke.app_summary(app)
    assert summary["helm_parameters"] == {"model.version": "1"}
    assert summary["compared_parameters"] == {}  # status not yet computed for the new source
    assert smoke.synced_and_healthy(summary)
    assert smoke.synced_and_healthy(summary, SHA)
    assert not smoke.synced_and_healthy(summary, "b" * 40)
    app["status"]["health"]["status"] = "Progressing"
    assert not smoke.synced_and_healthy(smoke.app_summary(app))
    assert smoke.parameter_list({"replicaCount": 2}) == [{"name": "replicaCount", "value": "2"}]


def test_deployment_settled_and_env(smoke: ModuleType) -> None:
    dep = {
        "metadata": {"generation": 3},
        "spec": {
            "replicas": 2,
            "template": {
                "spec": {"containers": [{"env": [{"name": "LOG_LEVEL", "value": "INFO"}]}]}
            },
        },
        "status": {
            "observedGeneration": 3,
            "replicas": 2,
            "updatedReplicas": 2,
            "readyReplicas": 2,
        },
    }
    assert smoke.deployment_settled(dep)
    assert smoke.container_env(dep, "LOG_LEVEL") == "INFO"
    assert smoke.container_env(dep, "NOPE") is None
    dep["status"]["readyReplicas"] = 1
    assert not smoke.deployment_settled(dep)
    dep["status"]["readyReplicas"] = 2
    dep["status"]["replicas"] = 3  # an old pod is still there
    assert not smoke.deployment_settled(dep)
    dep["status"]["replicas"] = 2
    dep["metadata"]["generation"] = 4  # a new spec not yet observed
    assert not smoke.deployment_settled(dep)
