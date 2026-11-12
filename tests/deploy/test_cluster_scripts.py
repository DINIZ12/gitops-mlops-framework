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


def test_helm_args_pin_version_context_and_digest(boot: ModuleType) -> None:
    args = boot.helm_args(
        image_tag_value="kind-abc", model_version=3, image_digest="sha256:" + "0" * 64
    )
    assert args[:3] == ["upgrade", "--install", "model-api"]
    assert args[args.index("--kube-context") + 1] == "kind-mlops"
    sets = [args[i + 1] for i, a in enumerate(args) if a == "--set"]
    assert "model.version=3" in sets
    assert "image.tag=kind-abc" in sets
    assert "image.digest=sha256:" + "0" * 64 in sets
    assert "--wait" in args
    with pytest.raises(boot.StepError):
        boot.helm_args(image_tag_value="kind-abc", model_version=0)


def test_image_tag_and_stamp(boot: ModuleType) -> None:
    from datetime import UTC, datetime

    assert boot.image_tag("fcd185c") == "kind-fcd185c"
    assert boot.utc_stamp(datetime(2026, 11, 12, 20, 15, 0, tzinfo=UTC)) == "20261112T201500Z"


def test_parse_ctr_images(boot: ModuleType) -> None:
    listing = (
        "REF TYPE DIGEST SIZE PLATFORMS LABELS\n"
        "docker.io/library/mlops-model-api:kind-x application/vnd.oci.image.index.v1+json "
        "sha256:aaa 233.2 MiB linux/amd64 -\n"
        "sha256:bbb application/vnd.oci.image.index.v1+json sha256:bbb 1 MiB linux/amd64 -\n"
    )
    parsed = boot.parse_ctr_images(listing)
    assert parsed["docker.io/library/mlops-model-api:kind-x"] == "sha256:aaa"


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
    assert args.replicas == 1
    assert not args.destroy
    assert boot.parse_args(["--destroy"]).destroy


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


def test_smoke_cli_requires_expected_version(smoke: ModuleType) -> None:
    with pytest.raises(SystemExit):
        smoke.parse_args(["smoke"])
    assert smoke.parse_args(["self-heal", "--replicas", "2"]).replicas == 2
