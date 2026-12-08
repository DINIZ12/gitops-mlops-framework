"""``wait-rollout`` against recorded Rollout status sequences (fake Kubernetes API)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from mlops_framework.cli import app
from mlops_framework.promotion.http import HttpResponse, RetryPolicy
from mlops_framework.promotion.rollout import (
    KubeClient,
    KubeEnv,
    KubeError,
    current_set_weight,
    observe,
    template_version,
    wait_rollout,
)
from mlops_framework.promotion.service import PromotionError, WaitTimeout

KUBE = "https://kube.test"
ROLLOUT_PATH = "/apis/argoproj.io/v1alpha1/namespaces/serving/rollouts/model-api"
RS_PATH = "/apis/apps/v1/namespaces/serving/replicasets"
STEPS = [
    {"setWeight": 25},
    {"analysis": {"templates": [{"templateName": "canary-health"}]}},
    {"setWeight": 50},
    {"analysis": {"templates": [{"templateName": "canary-health"}]}},
    {"setWeight": 100},
    {"analysis": {"templates": [{"templateName": "canary-health"}]}},
]


def rollout(
    version: int,
    *,
    generation: int = 5,
    observed: str | None = "5",
    phase: str | None = "Progressing",
    step: int | None = 0,
    current: str = "new",
    stable: str = "old",
    abort: bool = False,
    message: str | None = None,
    conditions: list[dict[str, Any]] | None = None,
    replicas: int = 1,
) -> dict[str, Any]:
    status: dict[str, Any] = {
        "phase": phase,
        "currentPodHash": current,
        "stableRS": stable,
        "observedGeneration": observed,
        "currentStepIndex": step,
        "conditions": conditions or [],
    }
    if abort:
        status["abort"] = True
    if message:
        status["message"] = message
    return {
        "metadata": {"name": "model-api", "namespace": "serving", "generation": generation},
        "spec": {
            "replicas": replicas,
            "selector": {"matchLabels": {"app.kubernetes.io/name": "model-api"}},
            "strategy": {"canary": {"steps": STEPS}},
            "template": {
                "metadata": {"labels": {"mlops-framework/model-version": str(version)}},
                "spec": {
                    "containers": [
                        {"name": "api", "env": [{"name": "MODEL_VERSION", "value": str(version)}]}
                    ]
                },
            },
        },
        "status": status,
    }


def rs(pod_hash: str, pods: int, ready: int, owner: str = "model-api") -> dict[str, Any]:
    return {
        "metadata": {
            "labels": {"rollouts-pod-template-hash": pod_hash},
            "ownerReferences": [{"kind": "Rollout", "name": owner}],
        },
        "status": {"replicas": pods, "readyReplicas": ready},
    }


class FakeKube:
    """Serves one recorded (Rollout, ReplicaSets) snapshot per poll; the last one repeats."""

    def __init__(self, snapshots: list[tuple[Any, list[Any]]]) -> None:
        self.snapshots = snapshots
        self.index = -1
        self.calls: list[tuple[str, Any, dict[str, str]]] = []

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: Any,
        json_body: Any = None,
        params: Any = None,
        timeout: float,
    ) -> HttpResponse:
        assert method == "GET"
        assert url.startswith(KUBE)
        assert timeout > 0
        path = url[len(KUBE) :]
        self.calls.append((path, params, dict(headers)))
        if path == ROLLOUT_PATH:
            self.index = min(self.index + 1, len(self.snapshots) - 1)
            body = self.snapshots[self.index][0]
            return HttpResponse(404 if body is None else 200, {}, copy.deepcopy(body))
        if path == RS_PATH:
            return HttpResponse(200, {}, {"items": copy.deepcopy(self.snapshots[self.index][1])})
        return HttpResponse(404, {}, {"message": "not found"})


def kube(fake: FakeKube, clock: Any, token_file: Path | None = None) -> KubeClient:
    return KubeClient(
        KUBE,
        token_file=token_file,
        transport=fake,
        clock=clock,
        policy=RetryPolicy(attempts=2, backoff_s=0.5, timeout_s=5.0),
    )


def watch(fake: FakeKube, clock: Any, version: int = 3, timeout: float = 600) -> dict[str, Any]:
    return wait_rollout(
        kube(fake, clock),
        namespace="serving",
        name="model-api",
        version=version,
        timeout=timeout,
        poll=5,
        clock=clock,
    )


HEALTHY_ONE_REPLICA = [
    # still on the old version (2) at the start
    (
        rollout(2, generation=4, observed="4", phase="Healthy", step=6, current="old"),
        [rs("old", 1, 1)],
    ),
    # Argo CD applied version 3; the controller has not observed it yet
    (rollout(3, observed="4", phase="Healthy", step=6, current="old"), [rs("old", 1, 1)]),
    (rollout(3, step=0), [rs("old", 1, 1), rs("new", 1, 0)]),
    (rollout(3, step=0), [rs("old", 1, 1), rs("new", 1, 1)]),
    (rollout(3, step=1), [rs("old", 1, 1), rs("new", 1, 1)]),
    (rollout(3, step=2), [rs("old", 1, 1), rs("new", 1, 1)]),
    (rollout(3, step=3), [rs("old", 1, 1), rs("new", 1, 1)]),
    (rollout(3, step=4), [rs("old", 1, 1), rs("new", 1, 1)]),
    (rollout(3, step=5), [rs("old", 0, 0), rs("new", 1, 1)]),
    (rollout(3, phase="Healthy", step=6, stable="new"), [rs("old", 0, 0), rs("new", 1, 1)]),
]


def test_healthy_canary_with_one_replica(fake_clock: Any) -> None:
    result = watch(FakeKube(HEALTHY_ONE_REPLICA), fake_clock)
    assert result["result"] == "healthy"
    assert result["version"] == 3
    assert result["desired_replicas"] == 1
    assert [s["set_weight"] for s in result["steps"]] == [25, 50, 100]
    first, second, third = result["steps"]
    assert (first["new_pods"], first["old_pods"], first["share"]) == (1, 1, 0.5)
    assert (second["new_pods"], second["old_pods"], second["share"]) == (1, 1, 0.5)
    assert (third["new_pods"], third["old_pods"], third["share"]) == (1, 0, 1.0)
    timeline = result["timeline"]
    assert timeline[0]["template_version"] == "2"
    assert not timeline[0]["on_new_version"]
    assert timeline[1]["template_version"] == "3"
    assert not timeline[1]["on_new_version"]
    assert timeline[-1]["phase"] == "Healthy"
    assert timeline[-1]["ready"] == 1
    for entry in timeline:
        assert {
            "t",
            "elapsed_s",
            "phase",
            "step_index",
            "set_weight",
            "new_pods",
            "old_pods",
            "new_ready",
            "old_ready",
            "ready",
        } <= set(entry)
    assert result["waited_s"] == pytest.approx(5 * (len(HEALTHY_ONE_REPLICA) - 1))
    json.dumps(result)  # one JSON document


def test_healthy_canary_with_four_replicas(fake_clock: Any) -> None:
    sequence = [
        (rollout(3, step=0, replicas=4), [rs("old", 3, 3), rs("new", 1, 1)]),
        (rollout(3, step=1, replicas=4), [rs("old", 3, 3), rs("new", 1, 1)]),
        (rollout(3, step=2, replicas=4), [rs("old", 2, 2), rs("new", 2, 1)]),
        (rollout(3, step=3, replicas=4), [rs("old", 2, 2), rs("new", 2, 2)]),
        (rollout(3, step=4, replicas=4), [rs("old", 0, 0), rs("new", 4, 4)]),
        (
            rollout(3, step=6, phase="Healthy", stable="new", replicas=4),
            [rs("old", 0, 0), rs("new", 4, 4), rs("other", 9, 9, owner="someone-else")],
        ),
    ]
    result = watch(FakeKube(sequence), fake_clock)
    assert result["result"] == "healthy"
    shares = [(s["new_pods"], s["old_pods"]) for s in result["steps"]]
    assert shares == [(1, 3), (2, 2), (4, 0)]  # decision D6, 4 replicas


def test_aborted_canary(fake_clock: Any) -> None:
    text = (
        'RolloutAborted: Rollout aborted update to revision 7: Metric "error-rate" assessed Failed'
    )
    sequence = [
        (rollout(3, step=0), [rs("old", 1, 1), rs("new", 1, 1)]),
        (rollout(3, step=1), [rs("old", 1, 1), rs("new", 1, 1)]),
        (
            rollout(
                3,
                step=0,
                phase="Degraded",
                abort=True,
                message=text,
                conditions=[
                    {
                        "type": "Progressing",
                        "status": "False",
                        "reason": "RolloutAborted",
                        "message": text,
                    }
                ],
            ),
            [rs("old", 1, 1), rs("new", 0, 0)],
        ),
    ]
    result = watch(FakeKube(sequence), fake_clock)
    assert result["result"] == "aborted"
    assert result["message"] == text
    assert result["phase"] == "Degraded"
    assert result["steps"][0]["reached"] is True
    assert result["steps"][0]["share"] == 0.5
    assert result["steps"][1] == {"step_index": 2, "set_weight": 50, "reached": False}


def test_analysis_failure_condition_without_abort_flag(fake_clock: Any) -> None:
    cond = [{"type": "Progressing", "reason": "AnalysisRunFailed", "message": "analysis failed"}]
    sequence = [
        (rollout(3, step=1, phase="Degraded", conditions=cond), [rs("old", 1, 1), rs("new", 1, 1)])
    ]
    result = watch(FakeKube(sequence), fake_clock)
    assert result["result"] == "aborted"
    assert result["message"] == "analysis failed"


def test_timeout_is_an_error_with_the_timeline(fake_clock: Any) -> None:
    sequence = [(rollout(3, step=0), [rs("old", 1, 1), rs("new", 1, 0)])]
    with pytest.raises(WaitTimeout) as info:
        watch(FakeKube(sequence), fake_clock, timeout=60)
    doc = info.value.document
    assert doc is not None
    assert doc["result"] == "timeout"
    assert doc["reason"] == "timeout"
    assert doc["reached_new_version"] is True
    assert len(doc["timeline"]) == 1
    assert fake_clock.t == pytest.approx(60)


def test_old_version_until_timeout(fake_clock: Any) -> None:
    sequence = [(rollout(2, phase="Healthy", step=6, current="old"), [rs("old", 1, 1)])]
    with pytest.raises(WaitTimeout) as info:
        watch(FakeKube(sequence), fake_clock, timeout=20)
    assert info.value.document["reached_new_version"] is False


def test_missing_optional_fields_do_not_crash(fake_clock: Any) -> None:
    bare = {"metadata": {"name": "model-api"}, "spec": {"template": {}}}
    with pytest.raises(WaitTimeout) as info:
        watch(FakeKube([(bare, [{"metadata": {}}])]), fake_clock, timeout=10)
    entry = info.value.document["timeline"][0]
    assert entry["phase"] is None
    assert entry["set_weight"] is None
    assert entry["new_pods"] == 0


def test_missing_rollout_is_an_error(fake_clock: Any) -> None:
    with pytest.raises(PromotionError, match="not found"):
        watch(FakeKube([(None, [])]), fake_clock)


def test_readers() -> None:
    assert (
        template_version(
            {"spec": {"containers": [{"env": [{"name": "MODEL_VERSION", "value": "8"}]}]}}
        )
        == "8"
    )
    assert template_version({"metadata": {"labels": {}}}) is None
    assert template_version(None) is None
    r = rollout(3, step=3)
    assert current_set_weight(r) == 50
    r["status"]["currentStepIndex"] = 6
    assert current_set_weight(r) == 100
    r["spec"]["strategy"]["canary"]["steps"] = [{"pause": {}}, {"setWeight": 30}]
    r["status"]["currentStepIndex"] = 0
    assert current_set_weight(r) == 0
    r["status"].pop("currentStepIndex")
    assert current_set_weight(r) is None
    obs = observe(rollout(3, observed=None), [], "model-api")
    assert obs.generation_observed is False
    obs = observe(rollout(3, observed="5", generation=5), [rs("new", 2, 1)], "model-api")
    assert (obs.new_pods, obs.new_ready, obs.ready) == (2, 1, 1)


def test_kube_client_token_and_errors(tmp_path: Path, fake_clock: Any) -> None:
    token = tmp_path / "token"
    token.write_text("sa-token-1\n", encoding="utf-8")
    fake = FakeKube(HEALTHY_ONE_REPLICA)
    client = kube(fake, fake_clock, token)
    client.get(ROLLOUT_PATH)
    assert fake.calls[0][2]["Authorization"] == "Bearer sa-token-1"
    token.write_text("sa-token-2", encoding="utf-8")  # rotated
    client.get(ROLLOUT_PATH)
    assert fake.calls[1][2]["Authorization"] == "Bearer sa-token-2"
    assert client.get("/nothing") is None

    class Forbidden:
        def request(self, *args: Any, **kwargs: Any) -> HttpResponse:
            return HttpResponse(403, {}, {"message": "rollouts is forbidden"})

    denied = KubeClient(KUBE, transport=Forbidden(), clock=fake_clock)
    with pytest.raises(KubeError, match="HTTP 403 rollouts is forbidden"):
        denied.get(ROLLOUT_PATH)


def test_kube_client_from_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    with pytest.raises(KubeError, match="MLOPS_KUBE_API_URL"):
        KubeClient.from_environment(KubeEnv())
    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "fd00::1")
    monkeypatch.setenv("KUBERNETES_SERVICE_PORT", "6443")
    inside = KubeClient.from_environment(KubeEnv())
    assert inside.api_url == "https://[fd00::1]:6443"
    assert inside.token_file is not None
    assert inside.token_file.name == "token"
    assert inside.transport.verify.endswith("ca.crt")  # type: ignore[attr-defined]
    monkeypatch.setenv("MLOPS_KUBE_API_URL", "http://127.0.0.1:8001")
    monkeypatch.setenv("MLOPS_KUBE_CA_FILE", str(tmp_path / "ca.crt"))
    outside = KubeClient.from_environment()
    assert outside.api_url == "http://127.0.0.1:8001"
    assert outside.token_file is None
    assert outside.transport.verify == str(tmp_path / "ca.crt")  # type: ignore[attr-defined]


def test_wait_rollout_command(monkeypatch: pytest.MonkeyPatch, fake_clock: Any) -> None:
    from mlops_framework.promotion import cli as promotion_cli

    runner = CliRunner()
    monkeypatch.setattr(promotion_cli, "_clock", lambda: fake_clock)
    fake = FakeKube(HEALTHY_ONE_REPLICA)
    monkeypatch.setattr(promotion_cli, "kube_client", lambda clock: kube(fake, clock))
    result = runner.invoke(app, ["promotion", "wait-rollout", "--version", "3"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["result"] == "healthy"

    stuck = FakeKube([(rollout(3, step=0), [rs("old", 1, 1), rs("new", 1, 0)])])
    monkeypatch.setattr(promotion_cli, "kube_client", lambda clock: kube(stuck, clock))
    result = runner.invoke(app, ["promotion", "wait-rollout", "--version", "3", "--timeout", "30"])
    assert result.exit_code == 1
    doc = json.loads(result.stdout)
    assert doc["reason"] == "timeout"
    assert "did not finish version 3" in doc["error"]

    aborted = FakeKube(
        [(rollout(3, step=0, phase="Degraded", abort=True, message="aborted"), [rs("old", 1, 1)])]
    )
    monkeypatch.setattr(promotion_cli, "kube_client", lambda clock: kube(aborted, clock))
    result = runner.invoke(app, ["promotion", "wait-rollout", "--version", "3"])
    assert result.exit_code == 0
    assert json.loads(result.stdout)["result"] == "aborted"


def test_wait_rollout_pushes_shares_and_rollout_seconds(
    monkeypatch: pytest.MonkeyPatch, fake_clock: Any, pushgateway: Any
) -> None:
    from datetime import UTC, datetime

    from mlops_framework.promotion import cli as promotion_cli

    monkeypatch.setattr(promotion_cli, "_clock", lambda: fake_clock)
    fake = FakeKube(HEALTHY_ONE_REPLICA)
    monkeypatch.setattr(promotion_cli, "kube_client", lambda clock: kube(fake, clock))
    merged_at = datetime.fromtimestamp(fake_clock.wall() - 100, UTC).isoformat()
    result = CliRunner().invoke(
        app, ["promotion", "wait-rollout", "--version", "3", "--merged-at", merged_at]
    )
    assert result.exit_code == 0, result.output
    doc = json.loads(result.stdout)
    assert doc["result"] == "healthy"
    assert doc["rollout_seconds"] == pytest.approx(100 + doc["waited_s"], abs=1)
    assert pushgateway.value("mlops_promotion_rollout_seconds") == doc["rollout_seconds"]
    reached = [s for s in doc["steps"] if s["reached"] and s["share"] is not None]
    assert reached
    for step in reached:
        value = pushgateway.value(
            "mlops_promotion_canary_share",
            step=str(step["step_index"]),
            set_weight=str(step["set_weight"]),
        )
        assert value == step["share"]
    assert pushgateway.value("mlops_promotion_rollout_timestamp_seconds", result="healthy")
    assert pushgateway.value("mlops_promotion_last_result", result="promoted") is None

    bad = CliRunner().invoke(
        app, ["promotion", "wait-rollout", "--version", "3", "--merged-at", "yesterday"]
    )
    assert bad.exit_code == 2


def test_wait_rollout_without_merge_time_has_no_seconds(
    monkeypatch: pytest.MonkeyPatch, fake_clock: Any, pushgateway: Any
) -> None:
    from mlops_framework.promotion import cli as promotion_cli

    monkeypatch.setattr(promotion_cli, "_clock", lambda: fake_clock)
    fake = FakeKube(HEALTHY_ONE_REPLICA)
    monkeypatch.setattr(promotion_cli, "kube_client", lambda clock: kube(fake, clock))
    result = CliRunner().invoke(app, ["promotion", "wait-rollout", "--version", "3"])
    doc = json.loads(result.stdout)
    assert doc["rollout_seconds"] is None
    assert pushgateway.value("mlops_promotion_rollout_seconds") is None
