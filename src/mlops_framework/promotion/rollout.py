"""Watch the Argo Rollouts ``Rollout`` of the model API until a release ends (decisions D5, D6).

The watcher reads the ``Rollout`` and its ReplicaSets through the Kubernetes API:

1. it waits until the pod template carries the expected model version (label
   ``mlops-framework/model-version`` or env ``MODEL_VERSION``) and the controller has observed
   that generation (``status.observedGeneration == metadata.generation``);
2. then until the release is healthy with every pod on the new version (``healthy``), or
   aborted / degraded by a failed analysis (``aborted``).

While it waits it records a timeline (time, phase, step index, set weight, pods and ready
pods of the new and of the old ReplicaSets) and from it the realised share of new pods at each
``setWeight`` step (decision D6). Every status field is optional: a missing one never stops the
watcher. Status fields: Argo Rollouts v1.10 ``RolloutStatus``.

Access: inside a pod the service account (token and CA under :data:`SERVICE_ACCOUNT_DIR`,
host from ``KUBERNETES_SERVICE_HOST``/``_PORT``); from a laptop ``MLOPS_KUBE_API_URL`` (for
example ``kubectl proxy`` at ``http://127.0.0.1:8001``) with optional ``MLOPS_KUBE_TOKEN_FILE``
and ``MLOPS_KUBE_CA_FILE``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

from pydantic_settings import BaseSettings, SettingsConfigDict

from mlops_framework.common.logging import get_logger
from mlops_framework.promotion.http import (
    HttpResponse,
    RequestsTransport,
    RetryPolicy,
    Transport,
    send,
)
from mlops_framework.promotion.service import Clock, PromotionError, WaitTimeout

log = get_logger(__name__)

SERVICE_ACCOUNT_DIR = Path("/var/run/secrets/kubernetes.io/serviceaccount")
VERSION_LABEL = "mlops-framework/model-version"
VERSION_ENV = "MODEL_VERSION"
POD_HASH_LABEL = "rollouts-pod-template-hash"
ABORT_REASONS = frozenset({"RolloutAborted", "AnalysisRunFailed"})


class KubeError(RuntimeError):
    """A Kubernetes API call failed."""


class KubeEnv(BaseSettings):
    """``MLOPS_KUBE_*`` settings for use outside the cluster."""

    model_config = SettingsConfigDict(env_prefix="MLOPS_", extra="ignore")

    kube_api_url: str | None = None
    kube_token_file: Path | None = None
    kube_ca_file: Path | None = None


class KubeClient:
    """Read-only GET calls on the Kubernetes API with a bearer token read from a file."""

    def __init__(
        self,
        api_url: str,
        *,
        token_file: Path | None = None,
        transport: Transport | None = None,
        policy: RetryPolicy | None = None,
        clock: Clock | None = None,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.token_file = token_file
        self.transport = transport or RequestsTransport()
        self.policy = policy or RetryPolicy(timeout_s=15.0)
        self.clock = clock or Clock()

    def __repr__(self) -> str:
        return f"KubeClient({self.api_url!r})"

    @classmethod
    def from_environment(cls, env: KubeEnv | None = None, clock: Clock | None = None) -> KubeClient:
        """In-cluster service account, or ``MLOPS_KUBE_API_URL`` when it is set."""
        env = env or KubeEnv()
        if env.kube_api_url:
            verify: bool | str = str(env.kube_ca_file) if env.kube_ca_file else True
            return cls(
                env.kube_api_url,
                token_file=env.kube_token_file,
                transport=RequestsTransport(verify=verify),
                clock=clock,
            )
        host = os.environ.get("KUBERNETES_SERVICE_HOST")
        port = os.environ.get("KUBERNETES_SERVICE_PORT", "443")
        if not host:
            raise KubeError(
                "no Kubernetes API: not in a pod (KUBERNETES_SERVICE_HOST is not set) and "
                "MLOPS_KUBE_API_URL is not set"
            )
        if ":" in host:  # IPv6 address
            host = f"[{host}]"
        return cls(
            f"https://{host}:{port}",
            token_file=SERVICE_ACCOUNT_DIR / "token",
            transport=RequestsTransport(verify=str(SERVICE_ACCOUNT_DIR / "ca.crt")),
            clock=clock,
        )

    def get(self, path: str, params: Mapping[str, Any] | None = None) -> Any:
        """JSON of ``GET path``; ``None`` for 404."""
        headers = {"Accept": "application/json"}
        if self.token_file is not None:
            # Read on every call: projected service-account tokens are rotated.
            token = self.token_file.read_text(encoding="utf-8").strip()
            headers["Authorization"] = f"Bearer {token}"
        label = f"GET {path}"
        resp: HttpResponse = send(
            self.transport,
            "GET",
            self.api_url + path,
            headers=headers,
            params=params,
            policy=self.policy,
            sleep=self.clock.sleep,
            wall_clock=self.clock.wall,
            label=label,
        )
        if resp.status == 404:
            return None
        if resp.status >= 400:
            raise KubeError(f"Kubernetes {label}: HTTP {resp.status} {resp.message}".rstrip())
        return resp.body


# --------------------------------------------------------------------------- pure readers
def _get(data: Any, *path: str) -> Any:
    node = data
    for part in path:
        if not isinstance(node, Mapping):
            return None
        node = node.get(part)
    return node


def template_version(template: Any) -> str | None:
    """Model version on a pod template: the label, else the ``MODEL_VERSION`` env value."""
    labels = _get(template, "metadata", "labels") or {}
    if isinstance(labels, Mapping) and labels.get(VERSION_LABEL) not in (None, ""):
        return str(labels[VERSION_LABEL])
    for container in _get(template, "spec", "containers") or []:
        for env in _get(container, "env") or []:
            if _get(env, "name") == VERSION_ENV and _get(env, "value") not in (None, ""):
                return str(env["value"])
    return None


def current_set_weight(rollout: Any) -> int | None:
    """Weight of the last ``setWeight`` step at or before the current step (100 when done).

    Same rule as the Argo Rollouts controller: past the last step the weight is 100; before
    any ``setWeight`` step it is 0; without canary steps it is unknown (``None``).
    """
    steps = _get(rollout, "spec", "strategy", "canary", "steps")
    if not isinstance(steps, Sequence) or not steps:
        return None
    index = _get(rollout, "status", "currentStepIndex")
    if not isinstance(index, int):
        return None
    if index >= len(steps):
        return 100
    for step in reversed(steps[: index + 1]):
        weight = _get(step, "setWeight")
        if isinstance(weight, int | float):
            return int(weight)
    return 0


def weight_steps(rollout: Any) -> list[tuple[int, int]]:
    """``(step index, weight)`` of every ``setWeight`` step."""
    steps = _get(rollout, "spec", "strategy", "canary", "steps") or []
    out = []
    for i, step in enumerate(steps):
        weight = _get(step, "setWeight")
        if isinstance(weight, int | float):
            out.append((i, int(weight)))
    return out


def _owned_by(rs: Any, name: str) -> bool:
    owners = _get(rs, "metadata", "ownerReferences") or []
    return any(_get(o, "kind") == "Rollout" and _get(o, "name") == name for o in owners)


@dataclass(frozen=True)
class Observation:
    """One reading of the Rollout and its ReplicaSets."""

    template_version: str | None
    generation_observed: bool
    phase: str | None
    message: str | None
    step_index: int | None
    set_weight: int | None
    new_pods: int
    old_pods: int
    new_ready: int
    old_ready: int
    current_hash: str | None
    stable_hash: str | None
    aborted: bool

    @property
    def ready(self) -> int:
        return self.new_ready + self.old_ready

    def key(self) -> tuple[Any, ...]:
        """The fields whose change makes a new timeline entry."""
        return (
            self.template_version,
            self.generation_observed,
            self.phase,
            self.message,
            self.step_index,
            self.set_weight,
            self.new_pods,
            self.old_pods,
            self.new_ready,
            self.old_ready,
            self.aborted,
        )


def observe(rollout: Any, replicasets: Sequence[Any], name: str) -> Observation:
    """Reduce a ``Rollout`` and the ReplicaSets of its namespace to an :class:`Observation`."""
    status = _get(rollout, "status") or {}
    spec_template = _get(rollout, "spec", "template")
    generation = _get(rollout, "metadata", "generation")
    observed = _get(status, "observedGeneration")
    current_hash = _get(status, "currentPodHash")
    stable_hash = _get(status, "stableRS") or _get(status, "canary", "stableRS")
    new_pods = old_pods = new_ready = old_ready = 0
    for rs in replicasets:
        if not _owned_by(rs, name):
            continue
        pod_hash = _get(rs, "metadata", "labels", POD_HASH_LABEL)
        pods = int(_get(rs, "status", "replicas") or 0)
        ready = int(_get(rs, "status", "readyReplicas") or 0)
        if current_hash is not None and pod_hash == current_hash:
            new_pods += pods
            new_ready += ready
        else:
            old_pods += pods
            old_ready += ready
    conditions = _get(status, "conditions") or []
    reasons = {_get(c, "reason") for c in conditions}
    message = _get(status, "message")
    if not message:
        for c in conditions:
            if _get(c, "reason") in ABORT_REASONS and _get(c, "message"):
                message = str(_get(c, "message"))
                break
    aborted = bool(_get(status, "abort")) or bool(reasons & ABORT_REASONS)
    return Observation(
        template_version=template_version(spec_template),
        generation_observed=(
            generation is not None and observed is not None and str(observed) == str(generation)
        ),
        phase=_get(status, "phase"),
        message=str(message) if message else None,
        step_index=_get(status, "currentStepIndex"),
        set_weight=current_set_weight(rollout),
        new_pods=new_pods,
        old_pods=old_pods,
        new_ready=new_ready,
        old_ready=old_ready,
        current_hash=current_hash,
        stable_hash=stable_hash,
        aborted=aborted,
    )


def is_healthy(obs: Observation) -> bool:
    """Healthy, fully promoted, and every pod (at least one) is a ready pod of the new version."""
    return (
        obs.phase == "Healthy"
        and obs.current_hash is not None
        and obs.current_hash == obs.stable_hash
        and obs.old_pods == 0
        and obs.new_pods > 0
        and obs.new_ready == obs.new_pods
    )


def realised_shares(
    timeline: Sequence[Mapping[str, Any]], steps: Sequence[tuple[int, int]]
) -> list[dict[str, Any]]:
    """Realised share of new pods at each ``setWeight`` step (decision D6).

    A step's reading is the last timeline entry whose step index lies between this
    ``setWeight`` step and the next one (so an analysis step at that weight counts).
    """
    out = []
    for n, (index, weight) in enumerate(steps):
        stop = steps[n + 1][0] if n + 1 < len(steps) else None
        entries = [
            e
            for e in timeline
            if e.get("on_new_version")
            and isinstance(e.get("step_index"), int)
            and e["step_index"] >= index
            and (stop is None or e["step_index"] < stop)
            and not e.get("aborted")
        ]
        if not entries:
            out.append({"step_index": index, "set_weight": weight, "reached": False})
            continue
        last = entries[-1]
        total = last["new_pods"] + last["old_pods"]
        out.append(
            {
                "step_index": index,
                "set_weight": weight,
                "reached": True,
                "new_pods": last["new_pods"],
                "old_pods": last["old_pods"],
                "new_ready": last["new_ready"],
                "old_ready": last["old_ready"],
                "share": round(last["new_pods"] / total, 4) if total else None,
            }
        )
    return out


# --------------------------------------------------------------------------- the watcher
def wait_rollout(
    kube: KubeClient,
    *,
    namespace: str,
    name: str,
    version: int,
    timeout: float,
    poll: float,
    clock: Clock | None = None,
) -> dict[str, Any]:
    """Watch the Rollout until version ``version`` is healthy or aborted.

    Returns the result document (``result`` ``healthy`` or ``aborted``); raises
    :class:`WaitTimeout` with the document (``result``/``reason`` ``timeout``) at the deadline
    and :class:`PromotionError` if the Rollout does not exist.
    """
    clock = clock or Clock()
    start = clock.monotonic()
    deadline = start + timeout
    ns = quote(namespace, safe="")
    rollout_path = f"/apis/argoproj.io/v1alpha1/namespaces/{ns}/rollouts/{quote(name, safe='')}"
    rs_path = f"/apis/apps/v1/namespaces/{ns}/replicasets"
    timeline: list[dict[str, Any]] = []
    last_key: tuple[Any, ...] | None = None
    rollout: Any = None
    started_new = False
    expected = str(version)

    def document(result: str, obs: Observation | None, **extra: Any) -> dict[str, Any]:
        steps = weight_steps(rollout) if rollout is not None else []
        replicas = _get(rollout, "spec", "replicas")
        return {
            "result": result,
            "version": version,
            "namespace": namespace,
            "name": name,
            "message": obs.message if obs else None,
            "phase": obs.phase if obs else None,
            "desired_replicas": replicas,
            "waited_s": round(clock.monotonic() - start, 3),
            "steps": realised_shares(timeline, steps),
            "timeline": timeline,
            **extra,
        }

    obs: Observation | None = None
    while True:
        rollout = kube.get(rollout_path)
        if rollout is None:
            raise PromotionError(f"Rollout {namespace}/{name} not found")
        selector = _get(rollout, "spec", "selector", "matchLabels") or {}
        params = (
            {"labelSelector": ",".join(f"{k}={v}" for k, v in sorted(selector.items()))}
            if selector
            else None
        )
        listing = kube.get(rs_path, params) or {}
        obs = observe(rollout, listing.get("items") or [], name)
        on_new = obs.template_version == expected and obs.generation_observed
        if obs.key() != last_key:
            last_key = obs.key()
            entry = {
                "t": clock.utc(),
                "elapsed_s": round(clock.monotonic() - start, 3),
                **{
                    k: v for k, v in asdict(obs).items() if k not in ("current_hash", "stable_hash")
                },
                "ready": obs.ready,
                "on_new_version": on_new,
            }
            timeline.append(entry)
            log.info(
                "rollout %s/%s: version=%s phase=%s step=%s weight=%s new=%d/%d old=%d/%d",
                namespace,
                name,
                obs.template_version,
                obs.phase,
                obs.step_index,
                obs.set_weight,
                obs.new_ready,
                obs.new_pods,
                obs.old_ready,
                obs.old_pods,
            )
        if on_new:
            if not started_new:
                started_new = True
                log.info("rollout %s/%s now targets version %s", namespace, name, expected)
            if obs.aborted:
                return document("aborted", obs)
            if is_healthy(obs):
                return document("healthy", obs)
        now = clock.monotonic()
        if now >= deadline:
            doc = document("timeout", obs, reason="timeout", reached_new_version=started_new)
            raise WaitTimeout(
                f"Rollout {namespace}/{name} did not finish version {version} within {timeout:g} s",
                doc,
            )
        clock.sleep(min(poll, deadline - now))
