"""scripts/load_test.py offline: computations, rules, command lines, tool check, a faked trial.

No Docker, no cluster, no network: the docker and kubectl calls go to fakes, the vegeta archive
is a small tar built here, the trips come from a synthetic validated batch.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import tarfile
import time
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from mlops_framework.common.storage import DataStore, raw_key
from mlops_framework.features.columns import REQUEST_FIELDS
from synth import make_raw_batch

REPO = Path(__file__).resolve().parents[2]
MS = 1_000_000  # ns
T0 = 1_765_000_000 * 1_000_000_000  # some Unix time in ns


@pytest.fixture(scope="module")
def lt() -> ModuleType:
    import importlib.util

    path = REPO / "scripts" / "load_test.py"
    spec = importlib.util.spec_from_file_location("_deploy_load_test", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def hit(lt: ModuleType, t_s: float, latency_ms: float, code: int = 200, error: str = "") -> Any:
    return lt.Hit(T0 + round(t_s * 1e9), code, round(latency_ms * MS), error)


# --------------------------------------------------------------------------- statistics
def test_percentiles_counts_and_rates(lt: ModuleType) -> None:
    hits = [hit(lt, i * 0.02, i + 1) for i in range(100)]  # 1..100 ms, 50 requests/s
    stats = lt.window_stats(hits)
    assert stats["requests"] == 100
    assert stats["successes_2xx"] == 100
    assert stats["errors"] == 0
    assert stats["error_share"] == 0
    assert stats["status_codes"] == {"200": 100}
    assert stats["first_errors"] == []
    # linear interpolation (numpy's default), seconds
    assert stats["latency_s"] == {
        "mean": 0.0505,
        "p50": 0.0505,
        "p95": 0.09505,
        "p99": 0.09901,
        "max": 0.1,
    }
    assert stats["offered_rate_per_s"] == pytest.approx(100 / 1.98, abs=1e-6)
    # 2xx answers / (end of the last answer - first send): 100 / (1.98 + 0.1)
    assert stats["successes_per_s"] == pytest.approx(100 / 2.08, abs=1e-6)


def test_timeouts_connection_errors_and_non_2xx_are_errors(lt: ModuleType) -> None:
    timeout = "Post http://x/v1/predict: context deadline exceeded"
    hits = [hit(lt, i * 0.1, 20) for i in range(95)]
    hits += [
        hit(lt, 10.0, 10_000, 0, timeout),
        hit(lt, 10.1, 10_000, 0, timeout),
        hit(lt, 10.2, 3, 0, "dial tcp: connection refused"),
        hit(lt, 10.3, 5, 500, "500 Internal Server Error"),
        hit(lt, 10.4, 5, 302),
    ]
    stats = lt.window_stats(hits)
    assert stats["requests"] == 100
    assert stats["successes_2xx"] == 95
    assert stats["errors"] == 5
    assert stats["error_share"] == 0.05
    assert stats["status_codes"] == {"0": 3, "200": 95, "302": 1, "500": 1}
    assert stats["first_errors"] == [
        timeout,
        "dial tcp: connection refused",
        "500 Internal Server Error",
        "HTTP 302",
    ]
    # the time-outs' 10 s are part of the latency statistics
    assert stats["latency_s"]["max"] == 10.0


def test_first_errors_keep_at_most_five_distinct_texts(lt: ModuleType) -> None:
    hits = [hit(lt, i, 5, 503, f"error {i % 7}") for i in range(30)]
    assert lt.window_stats(hits)["first_errors"] == [f"error {i}" for i in range(5)]


def test_empty_window(lt: ModuleType) -> None:
    stats = lt.window_stats([])
    assert stats["requests"] == 0
    assert stats["error_share"] is None
    assert stats["latency_s"]["p95"] is None


def test_last_60_s_window_is_separate_from_the_whole_level(lt: ModuleType) -> None:
    # 180 s at 1 request/s; only the last 5 requests are slow (200 ms)
    hits = [hit(lt, i, 200 if i >= 175 else 10) for i in range(180)]
    level = lt.level_summary(1, 180, hits, [], 0.0, 180.0)
    assert level["whole_level"]["requests"] == 180
    assert level["last_60_s"]["requests"] == 60  # sent at 120 s .. 179 s
    assert level["whole_level"]["latency_s"]["p95"] == 0.01
    assert level["last_60_s"]["latency_s"]["p95"] == 0.2
    assert lt.verdicts([{**level, "target_rate_per_s": 50}])["pr1_met"] is True


def test_short_level_window_is_the_whole_level(lt: ModuleType) -> None:
    hits = [hit(lt, i * 0.1, 10) for i in range(200)]
    level = lt.level_summary(10, 20, hits, [], 0.0, 20.0)
    assert level["last_60_s"]["requests"] == 200


def test_parse_results_csv(lt: ModuleType) -> None:
    text = (
        f"{T0},200,12345678,123,45,,eyJ9,rate-10,0,POST,http://h:1/v1/predict,\n"
        f'{T0 + 1},0,10000000000,123,0,"Post ""x"": context deadline exceeded, timeout",'
        ",rate-10,1,POST,http://h:1/v1/predict,\n"
    )
    first, second = lt.parse_results_csv(text)
    assert first == lt.Hit(T0, 200, 12_345_678, "")
    assert second.code == 0
    assert second.error == 'Post "x": context deadline exceeded, timeout'


# --------------------------------------------------------------------------- rules
def _level(
    rate: int,
    *,
    p95: float = 0.05,
    p95_last: float = 0.05,
    requests: int = 36_000,
    errors: int = 0,
    offered: float | None = 200.0,
    ready_max: int | None = 2,
) -> dict[str, Any]:
    return {
        "target_rate_per_s": rate,
        "whole_level": {
            "requests": requests,
            "errors": errors,
            "error_share": errors / requests if requests else None,
            "offered_rate_per_s": offered,
            "latency_s": {"p95": p95},
        },
        "last_60_s": {"latency_s": {"p95": p95_last}},
        "client_limited": False,
        "replicas": {"ready_max": ready_max},
    }


def test_pr1_boundary_and_last_window_does_not_count(lt: ModuleType) -> None:
    assert lt.verdicts([_level(50, p95=0.1)])["pr1_met"] is True
    assert lt.verdicts([_level(50, p95=0.100000001)])["pr1_met"] is False
    out = lt.verdicts([_level(50, p95=0.09, p95_last=0.5)])
    assert out["pr1_met"] is True
    assert out["pr1_basis"]["p95_last_60_s_s"] == 0.5
    assert lt.verdicts([_level(25)])["pr1_met"] is None  # no level of 50/s


def test_pr1_boundary_from_raw_results(lt: ModuleType) -> None:
    exactly = [hit(lt, i * 0.02, 100) for i in range(100)]
    above = [lt.Hit(h.ts_ns, 200, 100 * MS + 1) for h in exactly]
    for hits, met in ((exactly, True), (above, False)):
        level = lt.level_summary(50, 180, hits, [], 0.0, 180.0)
        assert lt.verdicts([level])["pr1_met"] is met


def test_pr2_boundaries(lt: ModuleType) -> None:
    def pr2(**kwargs: Any) -> bool | None:
        return lt.verdicts([_level(200, **kwargs)])["pr2_met"]

    assert pr2() is True
    assert pr2(errors=359) is True  # 0.997 %
    assert pr2(errors=360) is False  # exactly 1 %: not below
    assert pr2(offered=198.0) is True  # exactly 99 % of 200/s
    assert pr2(offered=197.999999) is False
    assert pr2(offered=None) is False
    assert pr2(ready_max=4) is True
    assert pr2(ready_max=5) is False
    assert pr2(ready_max=None) is None
    assert lt.verdicts([_level(100)])["pr2_met"] is None  # no level of 200/s


def test_level_of_300_does_not_change_pr2(lt: ModuleType) -> None:
    bad_300 = _level(300, errors=18_000, offered=150.0, ready_max=4)
    assert lt.verdicts([_level(200), bad_300])["pr2_met"] is True
    assert lt.verdicts([_level(200, errors=400), _level(300)])["pr2_met"] is False


def test_client_limited(lt: ModuleType) -> None:
    assert lt.client_limited(198.0, 200) is False
    assert lt.client_limited(197.99, 200) is True
    assert lt.client_limited(None, 200) is True
    assert lt.client_limited(9.9, 10) is False
    slow = [hit(lt, i * 0.2, 10) for i in range(900)]  # 5/s offered at a target of 10/s
    assert lt.level_summary(10, 180, slow, [], 0.0, 180.0)["client_limited"] is True
    full = [hit(lt, i * 0.1, 10) for i in range(1800)]
    assert lt.level_summary(10, 180, full, [], 0.0, 180.0)["client_limited"] is False


def test_rules_carry_the_report_limits(lt: ModuleType) -> None:
    assert lt.RULES["limits"] == {
        "pr1_rate_per_s": 50,
        "pr1_p95_max_s": 0.1,
        "pr2_rate_per_s": 200,
        "pr2_error_share_below": 0.01,
        "pr2_offered_min_share": 0.99,
        "pr2_max_ready_replicas": 4,
    }


# --------------------------------------------------------------------------- replicas
def _sample(t: float, ready: int, desired: int, **extra: Any) -> dict[str, Any]:
    return {
        "t_s": t,
        "utc": f"u{t}",
        "ready_replicas": ready,
        "hpa_current_replicas": extra.pop("current", desired),
        "hpa_desired_replicas": desired,
        "cpu_utilization_pct": extra.pop("cpu", 10),
        "pod_restarts": extra.pop("restarts", 0),
        "error": extra.pop("error", None),
    }


SAMPLES = [
    _sample(5, 1, 1),
    _sample(10, 1, 1),
    _sample(15, 1, 1, cpu=300),
    _sample(20, 1, 4, cpu=390),
    _sample(22, 0, 0, error="kubectl failed"),
    _sample(25, 2, 4),
    _sample(30, 4, 4, cpu=120),
    _sample(55, 4, 4, cpu=100),
]


def test_scale_up_times(lt: ModuleType) -> None:
    assert lt.scale_up(SAMPLES, 10, 50) == {
        "desired_before": 1,
        "desired_after": 4,
        "seconds_to_desired_increase": 10,
        "seconds_to_all_desired_ready": 20,
        "ready_after_level_end": False,
    }
    late = lt.scale_up(SAMPLES, 10, 27)
    assert late["seconds_to_all_desired_ready"] == 20
    assert late["ready_after_level_end"] is True
    none = lt.scale_up(SAMPLES, 30, 60)
    assert none["seconds_to_desired_increase"] is None
    assert none["seconds_to_all_desired_ready"] is None


def test_level_replicas(lt: ModuleType) -> None:
    out = lt.level_replicas(SAMPLES, 12, 50)
    assert out["ready_at_start"] == 1  # the sample at 10 s
    assert out["ready_at_end"] == 4
    assert out["ready_max"] == 4
    assert out["desired_max"] == 4
    assert out["cpu_utilization_pct_max"] == 390
    assert out["samples_in_level"] == 4  # 15, 20, 25, 30 (the failed reading is left out)


def test_return_to_minimum(lt: ModuleType) -> None:
    samples = [
        _sample(100, 4, 4),
        _sample(105, 4, 1, current=4),
        _sample(400, 1, 1, error="x"),
        _sample(405, 2, 1, current=1),
        _sample(410, 1, 1),
    ]
    assert lt.return_to_minimum(samples, 100, 1) == {"seconds": 310, "at_utc": "u410"}
    assert lt.return_to_minimum(samples[:4], 100, 1) is None


# --------------------------------------------------------------------------- command lines
def test_docker_and_vegeta_command_lines(lt: ModuleType) -> None:
    bin_dir, work = Path("C:/cache dir/vegeta/bin"), Path("C:/repo/reports/load-test-x")
    assert lt.runner_command("mlops-load-test-x", bin_dir, work) == [
        "run",
        "-d",
        "--rm",
        "--name",
        "mlops-load-test-x",
        "--network",
        "kind",
        "--mount",
        f"type=bind,source={bin_dir},target=/opt/vegeta,readonly",
        "--mount",
        f"type=bind,source={work},target=/work",
        lt.RUNNER_IMAGE,
        "sleep",
        "86400",
    ]
    assert lt.attack_command("c", 50, 180) == [
        "exec",
        "c",
        "/opt/vegeta/vegeta",
        "attack",
        "-format=json",
        "-targets=/work/raw/targets.jsonl",
        "-rate=50/1s",
        "-duration=180s",
        "-timeout=10s",
        "-keepalive=true",
        "-name=rate-50",
        "-output=/work/raw/level-050.bin",
    ]
    report, hist, encode = lt.report_commands("c", 300)
    head = ["exec", "c", "/opt/vegeta/vegeta"]
    raw = "/work/raw/level-300.bin"
    assert report == [*head, "report", "-type=json", "-output=/work/level-300-report.json", raw]
    assert hist == [
        *head,
        "report",
        "-type=hist[0,10ms,25ms,50ms,75ms,100ms,150ms,200ms,300ms,500ms,1s,2s,5s,10s]",
        "-output=/work/level-300-hist.txt",
        raw,
    ]
    assert encode == [*head, "encode", "-to=csv", "-output=/work/raw/level-300.csv", raw]


def test_targets_are_single_trip_posts_marked_not_live(lt: ModuleType) -> None:
    trip = {"pickup_datetime": "2023-12-01T08:31:30", "PULocationID": 166, "DOLocationID": 166}
    url = lt.target_url(30800)
    assert url == "http://mlops-control-plane:30800/v1/predict"
    (line,) = lt.target_lines([trip], url)
    target = json.loads(line)
    assert target["method"] == "POST"
    assert target["url"] == url
    assert target["header"] == {
        "Content-Type": ["application/json"],
        "X-Traffic-Class": ["warmup"],
    }
    assert json.loads(base64.b64decode(target["body"])) == {"trips": [trip]}


def test_runner_image_is_pinned_by_the_repository(lt: ModuleType) -> None:
    pinned = (REPO / "deploy" / "kind" / "airflow-values.yaml").read_text(encoding="utf-8")
    assert "@sha256:" in lt.RUNNER_IMAGE
    assert lt.RUNNER_IMAGE in pinned


def test_node_port_is_read_from_the_values_file(lt: ModuleType, tmp_path: Path) -> None:
    port = lt.read_node_port()
    cluster = yaml.safe_load((REPO / "deploy" / "kind" / "cluster.yaml").read_text("utf-8"))
    mapped = {
        m["containerPort"] for node in cluster["nodes"] for m in node.get("extraPortMappings", [])
    }
    assert port in mapped
    values = tmp_path / "values.yaml"
    values.write_text("service:\n  nodePort: 31234\n", encoding="utf-8")
    assert lt.read_node_port(values) == 31234
    values.write_text("image: {}\n", encoding="utf-8")
    with pytest.raises(lt.LoadTestError):
        lt.read_node_port(values)


# --------------------------------------------------------------------------- tool
def _archive(content: bytes = b"#!fake vegeta\n") -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        info = tarfile.TarInfo("vegeta")
        info.size = len(content)
        tar.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


def _sha(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def test_tool_download_is_verified_and_extracted(lt: ModuleType, tmp_path: Path) -> None:
    data = _archive()
    calls: list[str] = []

    def download(url: str, dest: Path) -> None:
        calls.append(url)
        dest.write_bytes(data)

    tool = lt.ensure_vegeta(tmp_path, download, expected=_sha(data))
    assert calls == [lt.VEGETA_URL]
    assert lt.VEGETA_URL.endswith("/v12.13.0/vegeta_12.13.0_linux_amd64.tar.gz")
    assert tool["downloaded_now"] is True
    assert (Path(tool["bin_dir"]) / "vegeta").read_bytes() == b"#!fake vegeta\n"
    again = lt.ensure_vegeta(tmp_path, download, expected=_sha(data))
    assert again["downloaded_now"] is False
    assert calls == [lt.VEGETA_URL]  # downloaded once


def test_tool_checksum_mismatch_is_refused(lt: ModuleType, tmp_path: Path) -> None:
    def download(url: str, dest: Path) -> None:
        dest.write_bytes(b"not the release archive")

    with pytest.raises(lt.ChecksumError, match="downloaded"):
        lt.ensure_vegeta(tmp_path, download)
    folder = tmp_path / f"vegeta-{lt.VEGETA_VERSION}"
    assert list(folder.iterdir()) == []  # nothing kept
    # a cached archive that changed is refused as well, and nothing is extracted
    (folder / lt.VEGETA_ASSET).write_bytes(_archive(b"other"))
    with pytest.raises(lt.ChecksumError, match="cached"):
        lt.ensure_vegeta(tmp_path, download)
    assert not (folder / "bin").exists()


# --------------------------------------------------------------------------- trips
@pytest.fixture(scope="module")
def data_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("data")
    batch = make_raw_batch("2023-12", n=3000, seed=7)
    DataStore.local(root).write_parquet(batch, "validated", raw_key("2023-12"))
    return root


def test_trip_choice_is_seeded_distinct_and_accepted(lt: ModuleType, data_root: Path) -> None:
    trips, source = lt.load_trips(data_root)
    assert len(trips) == 1000
    assert len({json.dumps(t, sort_keys=True) for t in trips}) == 1000
    assert all(tuple(t) == REQUEST_FIELDS for t in trips)
    again, _ = lt.load_trips(data_root)
    assert again == trips
    assert source["trips_sha256"] == _sha(json.dumps(trips, sort_keys=True).encode())
    other = lt.select_trips(
        DataStore.local(data_root).read_parquet("validated", raw_key("2023-12")), seed=43
    )
    assert other != trips


def test_missing_validated_batch_is_reported(lt: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(lt.LoadTestError, match="--data-root"):
        lt.load_trips(tmp_path)


# --------------------------------------------------------------------------- preconditions
IMAGE = "ghcr.io/diniz12/mlops-model-api@sha256:" + "c" * 64


def _serving(
    *, phase: str = "Healthy", ready: int = 1, minimum: int = 1, node_port: int = 30800
) -> dict[str, Any]:
    rollout = {
        "kind": "Rollout",
        "metadata": {"name": "model-api", "generation": 3},
        "spec": {
            "replicas": ready,
            "template": {
                "spec": {
                    "containers": [
                        {
                            "name": "model-api",
                            "image": IMAGE,
                            "env": [{"name": "MODEL_VERSION", "value": "1"}],
                        }
                    ]
                }
            },
        },
        "status": {
            "phase": phase,
            "readyReplicas": ready,
            "observedGeneration": "3",
            "currentPodHash": "h1",
            "stableRS": "h1",
            "updatedReplicas": ready,
            "replicas": ready,
        },
    }
    hpa = {
        "kind": "HorizontalPodAutoscaler",
        "metadata": {"name": "model-api"},
        "spec": {
            "minReplicas": minimum,
            "maxReplicas": 4,
            "metrics": [
                {
                    "type": "Resource",
                    "resource": {
                        "name": "cpu",
                        "target": {"type": "Utilization", "averageUtilization": 70},
                    },
                }
            ],
        },
        "status": {
            "currentReplicas": ready,
            "desiredReplicas": ready,
            "currentMetrics": [
                {
                    "type": "Resource",
                    "resource": {"name": "cpu", "current": {"averageUtilization": 3}},
                }
            ],
        },
    }
    pods = [
        {
            "kind": "Pod",
            "metadata": {
                "name": f"model-api-h1-{i}",
                "labels": {"app.kubernetes.io/name": "model-api"},
            },
            "status": {"containerStatuses": [{"restartCount": i, "imageID": IMAGE}]},
        }
        for i in range(ready)
    ]
    pods.append(
        {
            "kind": "Pod",
            "metadata": {
                "name": "warmup-x",
                "labels": {"app.kubernetes.io/name": "model-api-warmup"},
            },
            "status": {"containerStatuses": [{"restartCount": 9}]},
        }
    )
    service = {
        "kind": "Service",
        "metadata": {"name": "model-api"},
        "spec": {"ports": [{"port": 8000, "nodePort": node_port}]},
    }
    return {"kind": "List", "items": [rollout, hpa, *pods, service]}


def _core(*active: str) -> dict[str, Any]:
    pods = [
        {
            "kind": "Pod",
            "metadata": {"name": "open-pull-request-old"},
            "status": {"phase": "Succeeded"},
        },
        {"kind": "Pod", "metadata": {"name": "drift-abc"}, "status": {"phase": "Running"}},
    ]
    pods += [
        {"kind": "Pod", "metadata": {"name": n}, "status": {"phase": "Running"}} for n in active
    ]
    return {"kind": "List", "items": pods}


def test_preconditions_met_and_recorded(lt: ModuleType) -> None:
    pre = lt.preconditions(
        _serving(), _core(), values_node_port=30800, network_members=["mlops-control-plane"]
    )
    assert pre["ok"] is True
    assert pre["problems"] == []
    assert pre["deployed"]["model_version"] == "1"
    assert pre["deployed"]["image_digest"] == "sha256:" + "c" * 64
    assert pre["deployed"]["pods"] == ["model-api-h1-0"]
    assert pre["autoscaler"]["min_replicas"] == 1
    assert pre["autoscaler"]["max_replicas"] == 4
    assert pre["rollout"]["settled"] is True


@pytest.mark.parametrize(
    ("serving", "core", "members", "problem"),
    [
        ({"phase": "Progressing"}, (), ["mlops-control-plane"], "not Healthy"),
        ({"ready": 2}, (), ["mlops-control-plane"], "2 ready replicas, autoscaler minimum 1"),
        ({}, ("wait-rollout-abc",), ["mlops-control-plane"], "promotion run active"),
        ({"node_port": 30801}, (), ["mlops-control-plane"], "values file 30800"),
        ({}, (), ["other"], "not on the Docker network kind"),
    ],
)
def test_preconditions_refused(
    lt: ModuleType,
    serving: dict[str, Any],
    core: Sequence[str],
    members: list[str],
    problem: str,
) -> None:
    pre = lt.preconditions(
        _serving(**serving), _core(*core), values_node_port=30800, network_members=members
    )
    assert pre["ok"] is False
    assert any(problem in p for p in pre["problems"]), pre["problems"]


def test_sample_reads_replicas_cpu_and_restarts_of_api_pods_only(lt: ModuleType) -> None:
    sample = lt.sample_from_listing(_serving(ready=3, minimum=1))
    assert sample == {
        "ready_replicas": 3,
        "rollout_replicas": 3,
        "hpa_current_replicas": 3,
        "hpa_desired_replicas": 3,
        "cpu_utilization_pct": 3,
        "api_pods": 3,
        "pod_restarts": 0 + 1 + 2,  # the warm-up pod's 9 restarts are not counted
    }


# --------------------------------------------------------------------------- whole run (faked)
class FakeKubectl:
    def __init__(self, serving: dict[str, Any], core: dict[str, Any]) -> None:
        self.serving, self.core = serving, core
        self.calls: list[tuple[str, ...]] = []

    def __call__(self, args: Sequence[str]) -> str:
        self.calls.append(tuple(args))
        if "mlops-core" in args:
            return json.dumps(self.core)
        return json.dumps(self.serving)


class FakeDocker:
    """Answers the docker calls; writes what vegeta would write into the mounted folder."""

    def __init__(self, latency_ms: float = 20.0) -> None:
        self.calls: list[list[str]] = []
        self.work: Path | None = None
        self.latency_ms = latency_ms
        self.attacks: dict[str, tuple[int, int]] = {}

    def _host(self, container_path: str) -> Path:
        assert self.work is not None
        return self.work / container_path.removeprefix("/work/")

    def __call__(self, args: Sequence[str], timeout: float) -> tuple[int, str, str]:
        args = list(args)
        self.calls.append(args)
        if args[:2] == ["network", "inspect"]:
            members = {"id": {"Name": "mlops-control-plane"}}
            return 0, json.dumps([{"Name": "kind", "Containers": members}]), ""
        if args[0] == "info":
            return 0, "16 33000000000 29.1.3\n", ""
        if args[0] == "run":
            mount = next(a for a in args if a.endswith("target=/work"))
            self.work = Path(mount.split("source=", 1)[1].split(",target=")[0])
            return 0, "container-id\n", ""
        if args[0] == "rm":
            return 0, "", ""
        assert args[0] == "exec"
        verb = args[3]
        if verb == "-version":
            return 0, "Version: v12.13.0\nCommit: x\n", ""
        if verb == "attack":
            rate = int(next(a for a in args if a.startswith("-rate="))[6:].split("/")[0])
            seconds = int(next(a for a in args if a.startswith("-duration="))[10:-1])
            out = next(a for a in args if a.startswith("-output="))[8:]
            self.attacks[out] = (rate, seconds)
            self._host(out).write_bytes(b"gob")
            return 0, "", ""
        output = self._host(next(a for a in args if a.startswith("-output="))[8:])
        rate, seconds = self.attacks[args[-1]]
        n = rate * seconds
        if verb == "encode":
            rows = [
                f"{T0 + i * 1_000_000_000 // rate},200,{round(self.latency_ms * MS)},150,80,,"
                f"e30=,rate-{rate},{i},POST,http://mlops-control-plane:30800/v1/predict,"
                for i in range(n)
            ]
            output.write_text("\n".join(rows) + "\n", encoding="utf-8")
        elif "-type=json" in args:
            output.write_text(json.dumps({"requests": n, "status_codes": {"200": n}}), "utf-8")
        else:
            output.write_text("Bucket  #  %\n", encoding="utf-8")
        return 0, "", ""


def _ops(lt: ModuleType, kubectl: FakeKubectl, docker: FakeDocker, data: bytes) -> Any:
    def download(url: str, dest: Path) -> None:
        dest.write_bytes(data)

    return lt.Ops(
        kubectl=kubectl,
        docker=docker,
        download=download,
        sleep=lambda s: time.sleep(0.005),
    )


SAMPLES_WANTED = 3


def _attack_lasts_until_sampled(
    lt: ModuleType, kubectl: FakeKubectl, docker: FakeDocker, wanted: int, timeout_s: float = 30.0
) -> Any:
    """``docker`` whose ``attack`` call returns only after the sampler has read ``wanted`` times.

    Waits on the real clock, bounded by ``timeout_s`` (a slow runner makes the test slower,
    not failing).
    """
    sample_call = tuple(lt.SAMPLE_ARGS)

    def call(args: Sequence[str], timeout: float) -> tuple[int, str, str]:
        if len(args) > 3 and args[0] == "exec" and args[3] == "attack":
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                if kubectl.calls.count(sample_call) >= wanted:
                    break
                time.sleep(0.002)
        return docker(args, timeout)

    return call


def test_trial_is_marked_and_writes_its_folder(
    lt: ModuleType,
    data_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data = _archive()
    monkeypatch.setattr(lt, "VEGETA_SHA256", _sha(data))
    monkeypatch.setattr(lt, "SAMPLE_INTERVAL_S", 0.01)
    kubectl, docker = FakeKubectl(_serving(), _core()), FakeDocker()
    out = tmp_path / "trial"
    argv = ["--trial", "--out", str(out), "--data-root", str(data_root)]
    argv += ["--tool-cache", str(tmp_path / "cache"), "--return-limit", "10"]
    # The fake attack returns at once, so without this the number of samples that the sampler
    # thread writes would depend on how the machine schedules it. The attack now lasts until
    # the sampler has taken SAMPLES_WANTED samples, as the real 20 s attack lasts for many.
    attack_lasts = _attack_lasts_until_sampled(lt, kubectl, docker, SAMPLES_WANTED)
    code = lt.main(argv, ops=_ops(lt, kubectl, attack_lasts, data))
    assert code == 0
    printed = json.loads(capsys.readouterr().out)
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert printed == result
    assert result["trial"] is True
    assert result["status"] == "completed"
    assert result["pr1_met"] is None
    assert result["pr2_met"] is None
    assert result["verdicts"] == "not evaluated (trial)"
    assert result["settings"]["rates_per_s"] == [10]
    assert result["settings"]["step_seconds"] == 20
    (level,) = result["levels"]
    assert level["target_rate_per_s"] == 10
    assert level["whole_level"]["requests"] == 200
    assert level["whole_level"]["latency_s"]["p95"] == 0.02
    assert level["client_limited"] is False
    assert level["vegeta_report"] == {"requests": 200, "status_codes": {"200": 200}}
    assert result["return_to_minimum"]["reached"] is True
    assert result["preconditions"]["ok"] is True
    assert result["requests"]["target_url"] == "http://mlops-control-plane:30800/v1/predict"
    assert result["requests"]["trips"] == 1000
    for name in ("result.json", "samples.csv", "console.txt"):
        assert (out / name).is_file()
    for name in ("level-010-report.json", "level-010-hist.txt", "raw/targets.jsonl"):
        assert name in result["files"]
    attack = next(c for c in docker.calls if c[:1] == ["exec"] and c[3] == "attack")
    assert "-rate=10/1s" in attack
    assert "-duration=20s" in attack
    assert docker.calls[-1][:2] == ["rm", "-f"]
    samples = (out / "samples.csv").read_text(encoding="utf-8").splitlines()
    assert samples[0].startswith("t_s,utc,phase,ready_replicas")
    assert len(samples) - 1 >= SAMPLES_WANTED  # the header and at least the samples waited for
    assert result["samples"] == {"file": "samples.csv", "count": len(samples) - 1}


def test_git_ignores_only_the_raw_folder_of_a_result(lt: ModuleType) -> None:
    import subprocess

    folder = "reports/load-test-20261210T130000Z"
    stem = lt.level_stem(50)
    kept = [
        "result.json",
        "samples.csv",
        lt.CONSOLE_FILE,
        f"{stem}-report.json",
        f"{stem}-hist.txt",
    ]
    raw = [f"raw/{stem}.bin", f"raw/{stem}.csv", "raw/targets.jsonl"]

    def ignored(name: str) -> bool:
        proc = subprocess.run(
            ["git", "check-ignore", "-q", f"{folder}/{name}"], cwd=REPO, check=False
        )
        assert proc.returncode in (0, 1)
        return proc.returncode == 0

    assert [n for n in kept if ignored(n)] == []
    assert [n for n in raw if not ignored(n)] == []


def test_run_with_a_failed_precondition_sends_nothing(
    lt: ModuleType, data_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _archive()
    monkeypatch.setattr(lt, "VEGETA_SHA256", _sha(data))
    kubectl, docker = FakeKubectl(_serving(), _core("wait-merge-abc")), FakeDocker()
    out = tmp_path / "refused"
    argv = ["--out", str(out), "--data-root", str(data_root)]
    argv += ["--tool-cache", str(tmp_path / "cache")]
    assert lt.main(argv, ops=_ops(lt, kubectl, docker, data)) == 1
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert result["status"] == "refused"
    assert result["trial"] is False
    assert result["pr1_met"] is None
    assert "wait-merge-abc" in result["error"]
    assert result["levels"] == []
    assert not [c for c in docker.calls if c[0] in ("run", "exec", "rm")]


def test_existing_folder_is_refused(
    lt: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    existing = tmp_path / "load-test-x"
    existing.mkdir()
    (existing / "keep.txt").write_text("k", encoding="utf-8")
    with pytest.raises(lt.LoadTestError, match="exists"):
        lt.result_folder(existing, "20261209T000000Z", False)
    docker = FakeDocker()
    code = lt.main(["--out", str(existing)], ops=_ops(lt, FakeKubectl({}, {}), docker, b""))
    assert code == 1
    assert json.loads(capsys.readouterr().out)["status"] == "refused"
    assert [p.name for p in existing.iterdir()] == ["keep.txt"]
    assert docker.calls == []


def test_default_folders_name_trial_and_record_runs(lt: ModuleType) -> None:
    stamp = "20261210T130000Z"
    assert lt.result_folder(None, stamp, False) == REPO / "reports" / f"load-test-{stamp}"
    trial = lt.result_folder(None, stamp, True)
    assert trial == REPO / "reports" / f"load-test-trial-{stamp}"


def test_trial_takes_no_level_options(lt: ModuleType, capsys: pytest.CaptureFixture[str]) -> None:
    ops = _ops(lt, FakeKubectl({}, {}), FakeDocker(), b"")
    assert lt.main(["--trial", "--rates", "10,20"], ops=ops) == 1
    assert "--trial" in json.loads(capsys.readouterr().out)["error"]


def test_rates_option(lt: ModuleType) -> None:
    assert lt.parse_rates("10,25,50") == (10, 25, 50)
    for bad in ("", "10,0", "a", "10,10"):
        with pytest.raises(argparse.ArgumentTypeError, match="rates"):
            lt.parse_rates(bad)
