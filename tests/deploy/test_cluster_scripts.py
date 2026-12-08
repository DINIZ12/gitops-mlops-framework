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
def test_env_example_builds_every_secret(boot: ModuleType) -> None:
    env = boot.read_env_file(REPO / "deploy" / ".env.example")
    secrets = boot.build_secrets(env)
    where = {(s["metadata"]["namespace"], s["metadata"]["name"]): s for s in secrets}
    assert set(where) == {
        ("mlops-core", "postgres-credentials"),
        ("mlops-core", "s3-credentials"),
        ("mlops-core", "seaweedfs-s3-config"),
        ("serving", "predictions-writer"),
        ("monitoring", "grafana-admin"),
        ("mlops-core", "airflow-metadata"),
        ("mlops-core", "airflow-fernet-key"),
        ("mlops-core", "airflow-api-secret-key"),
        ("mlops-core", "airflow-jwt-secret"),
        ("mlops-core", "airflow-admin"),
    }
    for name in ("postgres-credentials", "s3-credentials"):
        assert set(where["mlops-core", name]["stringData"]) == set(boot.SECRET_KEYS[name])
    writer = where["serving", "predictions-writer"]["stringData"]
    assert set(writer) == {"AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_DEFAULT_REGION"}
    assert writer["AWS_ACCESS_KEY_ID"] == env["PREDICTIONS_WRITER_ACCESS_KEY_ID"]
    grafana = where["monitoring", "grafana-admin"]["stringData"]
    assert set(grafana) == {"admin-user", "admin-password"}
    assert json.loads(where["mlops-core", "seaweedfs-s3-config"]["stringData"]["s3.json"])


def test_missing_secret_value_is_an_error(boot: ModuleType) -> None:
    env = boot.read_env_file(REPO / "deploy" / ".env.example")
    env["S3_SECRET_ACCESS_KEY"] = ""
    with pytest.raises(boot.StepError, match="S3_SECRET_ACCESS_KEY"):
        boot.build_secrets(env)


def test_all_missing_keys_are_named_in_one_message(boot: ModuleType) -> None:
    env = boot.read_env_file(REPO / "deploy" / ".env.example")
    for key in ("GRAFANA_ADMIN_PASSWORD", "PREDICTIONS_WRITER_ACCESS_KEY_ID"):
        del env[key]
    with pytest.raises(boot.StepError) as info:
        boot.build_secrets(env)
    message = str(info.value)
    assert "GRAFANA_ADMIN_PASSWORD" in message
    assert "PREDICTIONS_WRITER_ACCESS_KEY_ID" in message
    assert ".env.example" in message
    assert env["S3_SECRET_ACCESS_KEY"] not in message  # names only, never values


def test_seaweedfs_identities(boot: ModuleType) -> None:
    env = boot.read_env_file(REPO / "deploy" / ".env.example")
    doc = json.loads(boot.seaweedfs_identities(env))
    ids = {i["name"]: i for i in doc["identities"]}
    assert set(ids) == {"predictions-writer", "anonymous"}
    assert sorted(ids["predictions-writer"]["actions"]) == ["List:predictions", "Write:predictions"]
    (cred,) = ids["predictions-writer"]["credentials"]
    assert cred["accessKey"] == env["PREDICTIONS_WRITER_ACCESS_KEY_ID"]
    assert "credentials" not in ids["anonymous"]
    assert sorted(ids["anonymous"]["actions"]) == ["List:tlc-mirror", "Read:tlc-mirror"]
    # the sha changes with the content, so the StatefulSet restarts on a new key
    other = dict(env, PREDICTIONS_WRITER_SECRET_ACCESS_KEY="another")
    assert boot.s3_config_sha256(env) != boot.s3_config_sha256(other)
    same = dict(env, PREDICTIONS_WRITER_ACCESS_KEY_ID=env["S3_ACCESS_KEY_ID"])
    with pytest.raises(boot.StepError, match="differ"):
        boot.seaweedfs_identities(same)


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
    assert "patches" not in doc
    patched = yaml.safe_load(
        boot.overlay_kustomization(REPO / "deploy" / "core", tmp_path, "kind-a", "f" * 64)
    )
    (patch,) = patched["patches"]
    assert patch["target"] == {"kind": "StatefulSet", "name": "seaweedfs"}
    assert boot.S3_CONFIG_ANNOTATION in patch["patch"]
    assert "f" * 64 in patch["patch"]


def test_platform_application_manifest_sets_only_own_sources(boot: ModuleType) -> None:
    import yaml

    base = yaml.safe_load(
        (REPO / "deploy" / "argocd" / "apps" / "kube-prometheus-stack.yaml").read_text("utf-8")
    )
    doc = boot.platform_application_manifest(base, "feat/x")
    revisions = {s["repoURL"]: s["targetRevision"] for s in doc["spec"]["sources"]}
    assert revisions[boot.REPO_URL] == "feat/x"
    assert revisions["https://prometheus-community.github.io/helm-charts"] == "94.4.0"
    assert {s["targetRevision"] for s in base["spec"]["sources"]} == {"main", "94.4.0"}
    versions = boot.application_versions(doc)
    assert versions["chart_sources"] == [
        {
            "chart": "kube-prometheus-stack",
            "repo_url": "https://prometheus-community.github.io/helm-charts",
            "version": "94.4.0",
        }
    ]
    assert versions["target_revision"] == "feat/x"
    single = yaml.safe_load(
        (REPO / "deploy" / "argocd" / "apps" / "monitoring-config.yaml").read_text("utf-8")
    )
    out = boot.platform_application_manifest(single, "feat/y")
    assert out["spec"]["source"]["targetRevision"] == "feat/y"
    assert boot.application_versions(out)["repository_paths"] == ["monitoring"]
    foreign = {"metadata": {"name": "x"}, "spec": {"source": {"repoURL": "https://e.org/r"}}}
    with pytest.raises(boot.StepError, match="no source"):
        boot.platform_application_manifest(foreign, "main")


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
        (REPO / "deploy" / "argocd" / "apps" / "model-api.yaml").read_text(encoding="utf-8")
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
    platform_result = {
        "applications": {
            name: {
                "chart_sources": [],
                "repository_paths": [],
                "target_revision": "x",
                "sync_status": "Synced",
                "health_status": "Healthy",
                "synced_revisions": ["s"],
                "seconds_applied_to_synced_healthy": 2.0,
            }
            for name in boot.PLATFORM_APPS
        }
    }
    monkeypatch.setattr(boot, "step_platform_apps", step("platform-apps", platform_result))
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
        "platform-apps",
        "application",
        "smoke",
    ]
    (platform_call,) = [args for name, args in report["calls"] if name == "platform-apps"]  # type: ignore[union-attr]
    assert platform_call[2:] == ("feat/x",)  # --revision; never the test-only parameters
    (app_call,) = [args for name, args in report["calls"] if name == "application"]  # type: ignore[union-attr]
    assert app_call[2:] == ("feat/x", {"a": "1"})
    state = report["state"]
    assert state["argocd"] == {"chart_version": "10.20.2", "app_version": "v3.6.3", "ui": "u"}  # type: ignore[index]
    assert state["test_only_helm_parameters"] == {"a": "1"}  # type: ignore[index]
    assert state["application"]["sync_status"] == "Synced"  # type: ignore[index]
    apps = state["applications"]  # type: ignore[index]
    assert list(apps) == [*boot.PLATFORM_APPS, "model-api"]
    assert apps["model-api"]["target_revision"] == "feat/x"
    assert apps["model-api"]["repository_paths"] == ["deploy/charts/model-api"]
    assert apps["kube-prometheus-stack"]["seconds_applied_to_synced_healthy"] == 2.0


def test_skip_deploy_skips_argocd_and_the_application(
    boot: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    report = _fake_bootstrap(boot, monkeypatch, tmp_path, ["--skip-deploy"])
    status = {s["name"]: s["status"] for s in report["steps"]}  # type: ignore[index]
    assert status["argocd"] == status["application"] == status["smoke"] == "skipped"
    assert status["platform-apps"] == "skipped"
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


def _rollout(**status: object) -> dict[str, object]:
    base: dict[str, object] = {
        "observedGeneration": "3",
        "phase": "Healthy",
        "currentPodHash": "aaa",
        "stableRS": "aaa",
        "replicas": 2,
        "updatedReplicas": 2,
        "readyReplicas": 2,
    }
    base.update(status)
    return {
        "metadata": {"generation": 3},
        "spec": {
            "replicas": 2,
            "strategy": {"canary": {"steps": STEPS}},
            "template": {
                "spec": {"containers": [{"env": [{"name": "LOG_LEVEL", "value": "INFO"}]}]}
            },
        },
        "status": base,
    }


STEPS = [
    {"setWeight": 25},
    {"analysis": {"templates": [{"templateName": "model-api-warmup"}]}},
    {"analysis": {"templates": [{"templateName": "model-api-readings"}]}},
    {"setWeight": 100},
    {"analysis": {"templates": [{"templateName": "model-api-readings"}]}},
]


def _pod(name: str, pod_hash: str, ready: bool = True, deleting: bool = False) -> dict[str, object]:
    meta: dict[str, object] = {
        "name": name,
        "labels": {"rollouts-pod-template-hash": pod_hash},
    }
    if deleting:
        meta["deletionTimestamp"] = "2026-12-08T10:00:00Z"
    return {
        "metadata": meta,
        "status": {"conditions": [{"type": "Ready", "status": "True" if ready else "False"}]},
    }


def test_rollout_settled_and_env(smoke: ModuleType) -> None:
    assert smoke.rollout_settled(_rollout())
    ro = _rollout()
    assert smoke.container_env(ro, "LOG_LEVEL") == "INFO"
    assert smoke.container_env(ro, "NOPE") is None
    assert not smoke.rollout_settled(_rollout(readyReplicas=1))
    assert not smoke.rollout_settled(_rollout(replicas=3))  # an old pod is still there
    assert not smoke.rollout_settled(_rollout(currentPodHash="bbb"))  # canary in progress
    assert not smoke.rollout_settled(_rollout(phase="Progressing"))
    assert not smoke.rollout_settled(_rollout(observedGeneration="2"))  # spec not yet observed
    ro = _rollout()
    del ro["spec"]["replicas"]  # type: ignore[attr-defined]  # autoscaler at 1 not yet applied
    assert not smoke.rollout_settled(ro)


def test_deployment_settled(smoke: ModuleType) -> None:
    dep = {
        "metadata": {"generation": 3},
        "spec": {"replicas": 2},
        "status": {
            "observedGeneration": 3,
            "replicas": 2,
            "updatedReplicas": 2,
            "readyReplicas": 2,
        },
    }
    assert smoke.deployment_settled(dep)
    dep["status"]["readyReplicas"] = 1
    assert not smoke.deployment_settled(dep)
    dep["status"]["readyReplicas"] = 2
    dep["metadata"]["generation"] = 4  # a new spec not yet observed
    assert not smoke.deployment_settled(dep)


def test_canary_step_names_and_weights(smoke: ModuleType) -> None:
    ro = _rollout()
    steps = smoke.canary_steps(ro)
    assert steps == STEPS
    assert smoke.canary_steps({"spec": {}}) == []
    assert smoke.step_name(None) == "done"
    assert smoke.step_name(STEPS[0]) == "setWeight 25"
    assert smoke.step_name(STEPS[1]) == "analysis model-api-warmup"
    assert smoke.step_name({"pause": {}}) == "pause"
    assert [smoke.step_weight(steps, i) for i in range(6)] == [25, 25, 25, 100, 100, 100]
    assert smoke.step_weight(steps, None) is None
    assert smoke.step_weight([{"pause": {}}, *steps], 0) == 0


def test_rollout_sample_and_timeline(smoke: ModuleType) -> None:
    ro = _rollout(currentPodHash="new", stableRS="old", currentStepIndex=1, phase="Progressing")
    pods = [
        _pod("api-new-1", "new"),
        _pod("api-old-1", "old"),
        _pod("api-old-2", "old", ready=False),
        _pod("api-old-3", "old", deleting=True),
    ]
    s = smoke.rollout_sample(ro, pods, 1.234)
    assert s["t"] == 1.23
    assert (s["step_index"], s["step"], s["weight"]) == (1, "analysis model-api-warmup", 25)
    assert (s["new_pods"], s["new_ready"], s["old_pods"], s["old_ready"]) == (1, 1, 2, 1)
    assert s["terminating"] == 1
    assert s["ready"] == 2
    assert s["new_pod_names"] == ["api-new-1"]
    done = smoke.rollout_sample(_rollout(currentStepIndex=5), [], 2.0)
    assert (done["step"], done["weight"]) == ("done", 100)
    same = {**s, "t": 9.0}
    changed = {**s, "t": 10.0, "step_index": 2}
    assert smoke.timeline_changes([s, same, changed]) == [s, changed]


def test_step_report_times_each_weight(smoke: ModuleType) -> None:
    def sample(t: float, index: int, new: int, old: int, cur: str = "new") -> dict[str, object]:
        return {
            "t": t,
            "current_hash": cur,
            "step_index": index,
            "new_ready": new,
            "old_ready": old,
        }

    samples = [
        sample(0.0, 0, 0, 2, cur="old"),  # before the release: ignored
        sample(1.0, 0, 0, 2),
        sample(2.0, 1, 1, 2),
        sample(3.0, 2, 1, 1),
        sample(10.0, 3, 1, 1),
        sample(11.0, 4, 2, 0),
        sample(20.0, 5, 2, 0),
    ]
    report = smoke.step_report(samples, STEPS, "new")
    assert [r["weight"] for r in report] == [25, 100]
    first, last = report
    assert (first["start_s"], first["end_s"], first["seconds"]) == (1.0, 10.0, 9.0)
    assert first["pods_at_analysis_start"] == {"new_ready": 1, "old_ready": 2}
    assert first["realised_share_new"] == round(1 / 3, 4)
    assert first["ready_pod_pairs_seen_new_old"] == [[1, 1], [1, 2]]
    assert (last["start_s"], last["end_s"], last["seconds"]) == (10.0, 20.0, 10.0)
    assert last["realised_share_new"] == 1.0
    assert smoke.step_report([], STEPS, "new")[0]["seconds"] is None


ANALYSIS_RUN = {
    "metadata": {
        "name": "model-api-new-2-2",
        "labels": {"step-index": "2", "rollouts-pod-template-hash": "new"},
    },
    "spec": {"templates": [{"templateName": "model-api-readings"}]},
    "status": {
        "phase": "Failed",
        "message": 'Metric "error-rate" assessed Failed',
        "metricResults": [
            {
                "name": "error-rate",
                "phase": "Failed",
                "measurements": [
                    {"phase": "Failed", "value": "[1]", "startedAt": "t1", "finishedAt": "t1"}
                ],
            },
            {
                "name": "p95-latency",
                "phase": "Running",
                "measurements": [{"phase": "Successful", "value": "[0.04]", "startedAt": "t1"}],
            },
            {
                "name": "warmup",
                "phase": "Successful",
                "measurements": [{"phase": "Successful", "metadata": {"job-name": "j1"}}],
            },
        ],
    },
}


def test_analysis_summary_and_failed_readings(smoke: ModuleType) -> None:
    run = smoke.analysis_summary(ANALYSIS_RUN)
    assert (run["name"], run["step_index"], run["phase"]) == ("model-api-new-2-2", 2, "Failed")
    assert run["templates"] == ["model-api-readings"]
    assert run["metrics"][2]["measurements"][0]["job"] == "j1"
    (failed,) = smoke.failed_readings([run])
    assert failed == {
        "run": "model-api-new-2-2",
        "step_index": 2,
        "metric": "error-rate",
        "phase": "Failed",
        "value": "[1]",
        "started": "t1",
        "message": None,
    }
    empty = smoke.analysis_summary({"metadata": {"name": "x", "labels": {"step-index": "?"}}})
    assert (empty["step_index"], empty["templates"], empty["metrics"]) == (None, None, [])
    assert smoke.failed_readings([empty]) == []


def test_warmup_isolation(smoke: ModuleType) -> None:
    records = [
        {"traffic_class": "warmup", "writer_id": "new-1"},
        {"traffic_class": "warmup", "writer_id": "new-1"},
        {"traffic_class": "live", "writer_id": "old-1"},
        {"traffic_class": "live", "writer_id": "new-1"},
    ]
    result = smoke.warmup_isolation(records, {"new-1"})
    assert result["ok"]
    assert result["warmup_records"] == 2
    assert result["live_records_by_pod"] == {"new-1": 1, "old-1": 1}
    bad = smoke.warmup_isolation(
        [*records, {"traffic_class": "warmup", "writer_id": "old-1"}], {"new-1"}
    )
    assert not bad["ok"]
    assert bad["warmup_records_on_other_pods"] == ["old-1"]
    assert not smoke.warmup_isolation(records[2:], {"new-1"})["ok"]  # no warm-up at all


def test_parse_prediction_key(smoke: ModuleType) -> None:
    key = (
        "green/dt=2023-12-14/model_version=1/"
        "model-api-79ddb7c87d-qkvxd-20261208T101500123456Z-000003.jsonl.gz"
    )
    parts = smoke.parse_prediction_key(key)
    assert parts == {
        "prefix": "green",
        "date": "2023-12-14",
        "version": "1",
        "writer": "model-api-79ddb7c87d-qkvxd",
        "ts": "20261208T101500123456Z",
        "seq": "000003",
    }
    assert smoke.parse_prediction_key("green/2023-12-14/x.jsonl.gz") is None


def test_effective_replicas(smoke: ModuleType) -> None:
    chart = {
        "replicaCount": 1,
        "autoscaling": {"enabled": False, "minReplicas": 1, "maxReplicas": 4},
    }
    assert smoke.effective_replicas(chart, {}, {}) == {"autoscaling": False, "fixed": 1}
    values = {"autoscaling": {"enabled": True}}
    on = smoke.effective_replicas(chart, values, {})
    assert on == {"autoscaling": True, "min": 1, "max": 4}
    raised = smoke.effective_replicas(chart, values, {"autoscaling.minReplicas": "2"})
    assert raised["min"] == 2


def test_autoscale_sample(smoke: ModuleType) -> None:
    hpa = {
        "status": {
            "currentReplicas": 2,
            "desiredReplicas": 3,
            "currentMetrics": [
                {
                    "type": "Resource",
                    "resource": {"name": "cpu", "current": {"averageUtilization": 91}},
                }
            ],
        }
    }
    ro = {"spec": {"replicas": 3}, "status": {"readyReplicas": 2}}
    assert smoke.autoscale_sample(hpa, ro) == {
        "hpa_current_replicas": 2,
        "hpa_desired_replicas": 3,
        "cpu_utilization_pct": 91,
        "rollout_replicas": 3,
        "ready_pods": 2,
    }
    assert smoke.autoscale_sample({}, {})["cpu_utilization_pct"] is None


# --------------------------------------------------------------------------- smoke (M3 platform)
REPO_URL = "https://github.com/DINIZ12/gitops-mlops-framework.git"


def _app(sources: list[dict[str, str]], sync: dict[str, object], health: str) -> dict[str, object]:
    key = "sources" if len(sources) > 1 else "source"
    spec = {key: sources if len(sources) > 1 else sources[0]}
    return {
        "metadata": {"name": "a"},
        "spec": spec,
        "status": {"sync": sync, "health": {"status": health}},
    }


def test_synced_at_multi_source(smoke: ModuleType) -> None:
    chart = {"repoURL": "https://charts.example", "chart": "c", "targetRevision": "1.0.0"}
    own = {"repoURL": REPO_URL, "targetRevision": "main", "ref": "values"}
    app = _app([chart, own], {"status": "Synced", "revisions": ["1.0.0", "abc"]}, "Healthy")
    assert smoke.synced_at(app, REPO_URL, "abc")
    assert not smoke.synced_at(app, REPO_URL, "def")  # values not yet at the new head
    assert smoke.app_overview(app)["revisions"] == ["1.0.0", "abc"]
    assert smoke.app_overview(app)["target_revisions"] == ["1.0.0", "main"]
    degraded = _app([chart, own], {"status": "Synced", "revisions": ["1.0.0", "abc"]}, "Degraded")
    assert not smoke.synced_at(degraded, REPO_URL, "abc")
    foreign = _app([chart], {"status": "Synced", "revision": "1.0.0"}, "Healthy")
    assert not smoke.synced_at(foreign, REPO_URL, "1.0.0")  # nothing from this repository


def test_synced_at_single_source(smoke: ModuleType) -> None:
    src = {"repoURL": REPO_URL, "path": "monitoring", "targetRevision": "main"}
    app = _app([src], {"status": "Synced", "revision": "abc"}, "Healthy")
    assert smoke.synced_at(app, REPO_URL, "abc")
    out_of_sync = _app([src], {"status": "OutOfSync", "revision": "abc"}, "Healthy")
    assert not smoke.synced_at(out_of_sync, REPO_URL, "abc")


def test_namespace_totals_and_target_summary(smoke: ModuleType) -> None:
    containers = [
        {"namespace": "monitoring", "mem_mib": {"mean": 100.04}, "cpu_pct": {"mean": 1.5}},
        {"namespace": "monitoring", "mem_mib": {"mean": 50.0}, "cpu_pct": {"mean": 0.25}},
        {"namespace": "serving", "mem_mib": {"mean": None}, "cpu_pct": {}},
    ]
    totals = smoke.namespace_totals(containers)
    assert list(totals) == ["monitoring", "serving"]
    assert totals["monitoring"] == {"mem_mib_mean": 150.0, "cpu_pct_mean": 1.75, "containers": 2}
    assert totals["serving"]["mem_mib_mean"] == 0.0
    targets = [
        {"labels": {"job": "model-api"}, "health": "up"},
        {"labels": {"job": "model-api"}, "health": "down"},
        {"labels": {"job": "kubelet"}, "health": "up"},
    ]
    assert smoke.target_summary(targets) == {
        "kubelet": {"up": 1},
        "model-api": {"up": 1, "down": 1},
    }


def test_alert_mail_helpers(smoke: ModuleType) -> None:
    from datetime import UTC, datetime, timedelta

    start = datetime(2026, 12, 8, 12, 0, tzinfo=UTC)
    alert = smoke.test_alert("Drill1", "d1", start, start + timedelta(minutes=10))
    assert alert["labels"] == {"alertname": "Drill1", "severity": "info", "drill_id": "d1"}
    assert alert["startsAt"] == "2026-12-08T12:00:00Z"
    assert alert["endsAt"] == "2026-12-08T12:10:00Z"
    good = {
        "Subject": "[FIRING:1] Drill1 (info d1)",
        "From": {"Address": "alertmanager@mlops.local"},
        "To": [{"Address": "operator@mlops.local"}],
    }
    assert smoke.mail_matches(good, "Drill1")
    assert not smoke.mail_matches(good, "Drill2")
    assert smoke.mail_check(good, "FIRING") == []
    assert smoke.mail_check(good, "RESOLVED")  # wrong status
    bad = dict(good, To=[{"Address": "someone@else"}], From={"Address": "x@y"})
    assert len(smoke.mail_check(bad, "FIRING")) == 2


def test_probe_pod_is_restricted(smoke: ModuleType) -> None:
    pod = smoke.probe_pod("p", "img:1", "print(1)")
    spec = pod["spec"]
    assert pod["metadata"]["namespace"] == "mlops-core"
    assert spec["securityContext"]["runAsNonRoot"] is True
    assert spec["automountServiceAccountToken"] is False
    (c,) = spec["containers"]
    assert c["securityContext"]["capabilities"] == {"drop": ["ALL"]}
    assert c["securityContext"]["readOnlyRootFilesystem"] is True
    assert set(c["resources"]["limits"]) == {"cpu", "memory"}
    script = smoke.PROBE_SCRIPT.format(base="http://s3:8333", mirror_path="/tlc-mirror/k")
    compile(script, "probe", "exec")  # the formatted probe is valid Python


def test_smoke_buckets_are_the_buckets_of_the_job(smoke: ModuleType) -> None:
    import yaml

    path = REPO / "deploy" / "core" / "mlops-core" / "create-buckets.yaml"
    job = next(d for d in yaml.safe_load_all(path.read_text("utf-8")) if d and d["kind"] == "Job")
    (c,) = job["spec"]["template"]["spec"]["containers"]
    env = {e["name"]: e.get("value") for e in c["env"]}
    assert set(smoke.BUCKETS) == set(env["MLOPS_BUCKETS"].split(","))


def test_port_forward_line(smoke: ModuleType) -> None:
    match = smoke.FORWARD_LINE.search("Forwarding from 127.0.0.1:53817 -> 9093\n")
    assert match is not None
    assert match[1] == "53817"
    assert smoke.FORWARD_LINE.search("error: unable to forward port") is None


# --------------------------------------------------------------------------- seed step
SECRETS = {"S3_ACCESS_KEY_ID": "seed-key", "S3_SECRET_ACCESS_KEY": "seed-secret", "S3_REGION": "r1"}


def test_seed_env_points_at_the_cluster_stores(boot: ModuleType) -> None:
    base = {"MLOPS_STORAGE_ROOT": "data", "MLOPS_STORAGE_KIND": "local", "PATH": "p"}
    env = boot.seed_env(SECRETS, base)
    assert env["MLOPS_STORAGE_KIND"] == "s3"
    assert env["MLOPS_S3_ENDPOINT_URL"] == "http://127.0.0.1:18333"
    assert (
        env["MLOPS_MLFLOW_TRACKING_URI"] == env["MLFLOW_TRACKING_URI"] == "http://127.0.0.1:15000"
    )
    assert (env["MLOPS_S3_ACCESS_KEY_ID"], env["AWS_ACCESS_KEY_ID"]) == ("seed-key", "seed-key")
    assert env["MLOPS_S3_SECRET_ACCESS_KEY"] == env["AWS_SECRET_ACCESS_KEY"] == "seed-secret"
    assert env["MLOPS_S3_REGION"] == env["AWS_DEFAULT_REGION"] == "r1"
    assert env["MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD"] == "false"
    assert "MLOPS_STORAGE_ROOT" not in env  # never the local data/ folder
    assert env["PATH"] == "p"
    with pytest.raises(boot.StepError, match="S3_SECRET_ACCESS_KEY"):
        boot.seed_env({"S3_ACCESS_KEY_ID": "k"}, {})


def test_seed_month_commands_and_mirror(boot: ModuleType, tmp_path: Path) -> None:
    mirror = tmp_path / "tlc mirror"
    assert boot.seed_month_commands("2023-09", mirror) == [
        (
            "ingest",
            ["ingestion", "ingest", "--month", "2023-09", "--source", str(mirror), "--json"],
        ),
        ("validate", ["validation", "run", "--month", "2023-09", "--json"]),
        ("features", ["features", "build", "--month", "2023-09"]),
    ]
    assert boot.seed_mirror(mirror, {}) == mirror
    assert boot.seed_mirror(None, {"TLC_MIRROR": str(mirror)}) == mirror
    assert boot.seed_mirror(None, {"TLC_MIRROR": " "}) is None
    assert boot.SEED_MONTHS == ("2023-09", "2023-10", "2023-11", "2023-12")


def test_seed_data_only_missing_months(
    boot: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[list[str]] = []

    def fake_run_json(cmd: list[str], env: dict[str, str], timeout: float) -> object:
        calls.append(cmd[cmd.index("ingestion") if "ingestion" in cmd else -6 :])
        if "validation" in cmd:
            return {"contract_failed": False, "months": [{"status": "pass"}]}
        return {"ok": True}

    monkeypatch.setattr(boot, "run_json", fake_run_json)
    monkeypatch.setattr(boot, "mlops_cli", lambda: ["mlops"])
    stored = {"features/green/2023-09/features.parquet", "features/green/2023-11/features.parquet"}

    def exists(stage: str, key: str) -> bool:
        return f"{stage}/{key}" in stored

    detail = boot.seed_data({}, tmp_path, exists)
    assert detail["already_stored"] == ["2023-09", "2023-11"]
    assert sorted(detail["seeded"]) == ["2023-10", "2023-12"]
    assert len(calls) == 6
    # nothing missing: no command and no mirror needed
    calls.clear()
    assert boot.seed_data({}, None, lambda stage, key: True)["seeded"] == {}
    assert calls == []
    with pytest.raises(boot.StepError, match="TLC_MIRROR"):
        boot.seed_data({}, None, exists)


def test_seed_data_stops_on_a_failed_contract(
    boot: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(boot, "mlops_cli", lambda: ["mlops"])
    monkeypatch.setattr(
        boot, "run_json", lambda cmd, env, timeout: {"contract_failed": True, "months": []}
    )
    with pytest.raises(boot.StepError, match="2023-09 failed the data contract"):
        boot.seed_data({}, tmp_path, lambda stage, key: False)


@pytest.fixture
def seed_fakes(
    boot: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> list[list[str]]:
    commands: list[list[str]] = []
    monkeypatch.setattr(boot, "read_env_file", lambda path: dict(SECRETS))
    monkeypatch.setattr(boot, "cluster_store_exists", lambda env: lambda stage, key: True)
    monkeypatch.setattr(boot, "mlops_cli", lambda: ["mlops"])
    monkeypatch.setattr(boot, "REPORT_DIR", tmp_path)

    def fake_run_json(cmd: list[str], env: dict[str, str], timeout: float) -> object:
        assert env["MLOPS_STORAGE_KIND"] == "s3"
        commands.append(cmd[1:])
        return {"status": "ok", "written": False}

    def fake_run(cmd: list[str], **kwargs: object) -> object:
        commands.append(cmd[1:])
        out = Path(cmd[cmd.index("--output") + 1])
        out.write_text(
            json.dumps(
                {
                    "batch": "2023-12",
                    "seed": 42,
                    "run_id": "r",
                    "registered_version": "1",
                    "gate": {"verdict": "pass", "passed": True},
                    "metrics": {},
                    "n_trees": 1,
                    "booster_sha256": "b",
                    "lineage": {},
                    "cost": {},
                }
            ),
            encoding="utf-8",
        )
        return None

    monkeypatch.setattr(boot, "run_json", fake_run_json)
    monkeypatch.setattr(boot, "run", fake_run)
    monkeypatch.setattr(boot, "training_summary", lambda run: {**run, "gate_verdict": "pass"})
    return commands


def test_seed_with_existing_champion_publishes_reference_only(
    boot: ModuleType, monkeypatch: pytest.MonkeyPatch, seed_fakes: list[list[str]]
) -> None:
    monkeypatch.setattr(boot, "champion_version", lambda: 1)
    detail = boot.step_seed("2023-12", "s", False, None, train=True, mirror=None)
    assert seed_fakes == [["monitoring", "publish-reference", "--version", "1"]]
    assert "already has @champion = version 1" in detail["skipped_training"]
    assert detail["data"]["seeded"] == {}


def test_seed_without_champion_trains_and_bootstraps(
    boot: ModuleType, monkeypatch: pytest.MonkeyPatch, seed_fakes: list[list[str]]
) -> None:
    monkeypatch.setattr(boot, "champion_version", lambda: None)
    detail = boot.step_seed("2023-12", "s", False, None, train=True)
    assert seed_fakes[0][:3] == ["training", "run", "--batch"]
    assert seed_fakes[1] == ["registry", "bootstrap-champion", "--version", "1"]
    assert detail["training"]["registered_version"] == "1"
    seed_fakes.clear()
    skipped = boot.step_seed("2023-12", "s", False, None, train=False)
    assert skipped["skipped_training"] == "--skip-train"
    assert seed_fakes == []


def test_skip_train_still_seeds_the_data(
    boot: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: dict[str, object] = {}

    def fake_seed(*args: object, **kwargs: object) -> dict[str, object]:
        seen.update(kwargs)
        return {}

    report = _fake_bootstrap(boot, monkeypatch, tmp_path, ["--skip-deploy"])
    assert {name for name, _ in report["calls"]} >= {"seed"}  # type: ignore[union-attr]
    monkeypatch.setattr(boot, "step_seed", fake_seed)
    monkeypatch.setattr(boot, "step_argocd", lambda tools: {})
    for name in ("preflight", "cluster", "images", "secrets", "core"):
        monkeypatch.setattr(boot, f"step_{name}", lambda *a, **k: {})
    assert boot.main(["--skip-train", "--skip-deploy", "--mirror", str(tmp_path)]) == 0
    assert seen == {"train": False, "mirror": tmp_path}


# --------------------------------------------------------------------------- dag-run
def test_pod_cgroup_paths(smoke: ModuleType) -> None:
    pod = {
        "metadata": {"uid": "ab-cd"},
        "status": {
            "qosClass": "Burstable",
            "containerStatuses": [
                {"name": "base", "containerID": "containerd://c1"},
                {"name": "sidecar", "containerID": "containerd://c2"},
            ],
        },
    }
    paths = smoke.pod_cgroup_paths(pod)
    root = smoke.CGROUP_PODS
    assert paths["pod"] == (
        f"{root}/kubelet-kubepods-burstable.slice/kubelet-kubepods-burstable-podab_cd.slice"
    )
    assert paths["base"] == f"{paths['pod']}/cri-containerd-c1.scope"
    pod["status"] = {"qosClass": "Guaranteed"}
    assert smoke.pod_cgroup_paths(pod) == {"pod": f"{root}/kubelet-kubepods-podab_cd.slice"}


def test_parse_memory_peaks(smoke: ModuleType) -> None:
    text = "p1:pod 1048576\np1:base 524288\np2:pod \ngarbage\n"
    assert smoke.parse_memory_peaks(text) == {"p1:pod": 1048576, "p1:base": 524288}


def test_dag_run_arguments(smoke: ModuleType) -> None:
    args = smoke.parse_args(
        [
            "dag-run",
            "--dag-id",
            "ingestion",
            "--conf",
            '{"month": "2024-01"}',
            "--follow",
            "training",
            "--memory-task",
            "validate_contract",
            "--mail-limit",
            "300",
        ]
    )
    assert (args.dag_id, args.follow, args.memory_task) == (
        "ingestion",
        ["training"],
        ["validate_contract"],
    )
    assert args.mail_limit == 300.0
    with pytest.raises(SystemExit):
        smoke.parse_args(["dag-run", "--dag-id", "platform_smoke"])
