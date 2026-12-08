"""``mlops promotion ...``: promotion pull requests, merge, revert and the release watch.

Every command prints one JSON document on stdout. Expected outcomes end with exit code 0 and
are told apart by fields (``status``, ``merged``/``reason``, ``result``); exit code 1 means an
error or a time-out, and the document then carries ``error`` (and ``reason: "timeout"`` for a
time-out). Logs go to stderr.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Annotated, Any, NoReturn

import typer

if TYPE_CHECKING:
    from mlops_framework.common.config import Settings
    from mlops_framework.promotion.http import Transport
    from mlops_framework.promotion.service import Clock, Promoter, VersionFacts

app = typer.Typer(
    help="Promote a model version through a pull request and watch its release.",
    no_args_is_help=True,
)

TimeoutOpt = Annotated[
    float | None,
    typer.Option("--timeout", help="Seconds to wait (default: configs/promotion.yaml)."),
]


# ---------------------------------------------------------------- seams for tests
def _transport() -> Transport:
    """HTTP transport of the GitHub client (tests replace it with a fake API)."""
    from mlops_framework.promotion.http import RequestsTransport

    return RequestsTransport()


def _clock() -> Clock:
    from mlops_framework.promotion.service import Clock

    return Clock()


def _version_facts(settings: Settings, version: int) -> VersionFacts:
    """Registry facts of ``version`` (MLflow; tests replace this)."""
    from mlops_framework.common.mlflow_env import prepare_mlflow_client_env

    prepare_mlflow_client_env()
    import mlflow

    from mlops_framework.promotion.service import version_facts

    names = settings.base.mlflow
    mlflow.set_tracking_uri(names.tracking_uri)
    return version_facts(names.registered_model_name, version, names.challenger_alias)


def kube_client(clock: Clock) -> Any:
    """Kubernetes client from the pod's service account or ``MLOPS_KUBE_*`` (tests replace it)."""
    from mlops_framework.promotion.rollout import KubeClient

    return KubeClient.from_environment(clock=clock)


def _tracking(settings: Settings) -> None:
    from mlops_framework.common.mlflow_env import prepare_mlflow_client_env

    prepare_mlflow_client_env()
    import mlflow

    mlflow.set_tracking_uri(settings.base.mlflow.tracking_uri)


def registry_promote(settings: Settings, version: int, approver: str, pr: int) -> dict[str, Any]:
    """``mlops registry promote`` for a proven merged promotion pull request (``finalize``).

    The merged pull request names ``version``, so ``@challenger`` is not required (a newer
    version may hold it by now; it stays there); a version tagged ``release_result=reverted``
    is refused. MLflow and the data store; tests replace it.
    """
    from mlops_framework.registry.cli import reference_publisher
    from mlops_framework.registry.service import promote_version

    _tracking(settings)
    names = settings.base.mlflow
    return promote_version(
        names.registered_model_name,
        version,
        approver=approver,
        pr=pr,
        publish=reference_publisher(),
        champion_alias=names.champion_alias,
        challenger_alias=names.challenger_alias,
        require_challenger=False,
        refuse_reverted=True,
    )


def registry_mark_reverted(settings: Settings, version: int, revert_pr: int) -> dict[str, str]:
    """Release tags of a reverted version (MLflow; tests replace it)."""
    from mlops_framework.registry.service import mark_reverted

    _tracking(settings)
    return mark_reverted(settings.base.mlflow.registered_model_name, version, revert_pr=revert_pr)


def push_promotion_metrics(settings: Settings, registry: Any) -> dict[str, Any]:
    """Push to the Pushgateway of ``configs/monitoring.yaml`` (``MLOPS_PUSHGATEWAY_URL``)."""
    from mlops_framework.promotion.metrics import push_metrics

    return push_metrics(settings.monitoring.pushgateway.url, registry)


# ---------------------------------------------------------------- helpers
def emit(document: dict[str, Any]) -> None:
    """Print the result document."""
    typer.echo(json.dumps(document, indent=2, default=str))


def fail(exc: BaseException) -> NoReturn:
    """Print the error document (stdout) and message (stderr); exit 1."""
    document = dict(getattr(exc, "document", None) or {"status": "error"})
    document["error"] = str(exc)
    emit(document)
    typer.echo(f"error: {exc}", err=True)
    raise typer.Exit(code=1)


def expected_errors() -> tuple[type[BaseException], ...]:
    """Exceptions that end a command with an error document instead of a traceback."""
    from mlops_framework.promotion.github import GitHubAuthError, GitHubError
    from mlops_framework.promotion.http import TransportError
    from mlops_framework.promotion.rollout import KubeError
    from mlops_framework.promotion.service import PromotionError
    from mlops_framework.promotion.values import ValuesFileError

    return (
        PromotionError,
        GitHubError,
        GitHubAuthError,
        TransportError,
        KubeError,
        ValuesFileError,
    )


def promoter(settings: Settings | None = None) -> Promoter:
    """Promoter for ``configs/promotion.yaml`` authenticated as the GitHub App."""
    from mlops_framework.common.config import Settings
    from mlops_framework.promotion.github import client_from_env
    from mlops_framework.promotion.service import Promoter

    settings = settings or Settings()
    cfg = settings.promotion
    gh = client_from_env(cfg.repository, transport=_transport())
    return Promoter(gh, cfg, model_name=settings.base.mlflow.registered_model_name, clock=_clock())


# ---------------------------------------------------------------- commands
@app.command("open")
def open_cmd(
    version: Annotated[
        int, typer.Option("--version", help="Registered model version (@challenger).")
    ],
    check_deployed_first: Annotated[
        bool,
        typer.Option(
            "--check-deployed-first",
            help="Read the values file on the base branch before the registry: a version it "
            "already serves gives status already_deployed (exit 0) even without @challenger.",
        ),
    ] = False,
) -> None:
    """Open the pull request that sets model.version to VERSION (or report already_deployed)."""
    from mlops_framework.common.config import Settings

    errors = expected_errors()
    settings = Settings()
    try:
        if check_deployed_first:
            deployed = deployed_document(promoter(settings), version)
            if deployed is not None:
                emit(deployed)
                return
        facts = _version_facts(settings, version)
        emit(promoter(settings).open(facts))
    except errors as exc:
        fail(exc)


def deployed_document(p: Promoter, version: int) -> dict[str, Any] | None:
    """The ``already_deployed`` document of ``open`` when the values file at the head of the
    base branch already holds ``version``; otherwise ``None`` (reads only)."""
    base_sha = p._base()
    _, _, current = p._values_at(base_sha)
    if current != version:
        return None
    return {
        "status": "already_deployed",
        "version": version,
        "previous_version": current,
        "base_sha": base_sha,
        "values_file": p.cfg.values_file,
        "checked_before_registry": True,
    }


@app.command("wait-merge")
def wait_merge_cmd(
    pr: Annotated[int, typer.Option("--pr", help="Pull-request number.")],
    mode: Annotated[
        str | None,
        typer.Option("--mode", help="auto (the App merges on a green check) or manual."),
    ] = None,
    timeout: TimeoutOpt = None,
) -> None:
    """Wait until the pull request is merged or closed; in auto mode merge it on a green check."""
    from mlops_framework.common.config import Settings
    from mlops_framework.promotion.metrics import attach, result_registry

    if mode not in (None, "auto", "manual"):
        raise typer.BadParameter("--mode must be auto or manual", param_hint="--mode")
    errors = expected_errors()
    settings = Settings()
    try:
        p = promoter(settings)
        chosen = mode or p.cfg.mode
        result = p.wait_merge(pr, mode=chosen, timeout=timeout)  # type: ignore[arg-type]
    except errors as exc:
        fail(exc)
    if not result["merged"]:
        registry = result_registry("not_merged", result.get("version"))
        attach(result, push_promotion_metrics(settings, registry))
    emit(result)


@app.command("finalize")
def finalize_cmd(
    version: Annotated[int, typer.Option("--version", min=1, help="Promoted model version.")],
    pr: Annotated[int, typer.Option("--pr", help="The merged promotion pull request.")],
) -> None:
    """After the merge and a healthy rollout: make VERSION the champion, approver = merger."""
    from mlops_framework.common.config import Settings
    from mlops_framework.promotion.metrics import attach, result_registry
    from mlops_framework.registry.service import PromotionRefusedError

    errors = (*expected_errors(), PromotionRefusedError, ValueError, FileNotFoundError)
    settings = Settings()
    try:
        merged = promoter(settings).merged_promotion(pr, version)
        result = registry_promote(settings, version, str(merged.merged_by), pr)
    except errors as exc:
        fail(exc)
    result.update(pr=pr, merged_by=merged.merged_by, merge_sha=merged.merge_commit_sha)
    attach(result, push_promotion_metrics(settings, result_registry("promoted", version)))
    emit(result)


@app.command("revert")
def revert_cmd(
    pr: Annotated[int, typer.Option("--pr", help="The merged promotion pull request.")],
    timeout: TimeoutOpt = None,
) -> None:
    """Set model.version back to the version before promotion pull request PR and merge it."""
    from mlops_framework.common.config import Settings
    from mlops_framework.promotion.metrics import attach, result_registry

    errors = expected_errors()
    settings = Settings()
    try:
        result = promoter(settings).revert(pr, timeout=timeout)
    except errors as exc:
        fail(exc)
    if result["status"] == "reverted":
        try:
            result["tags_written"] = registry_mark_reverted(
                settings, result["version"], result["pr"]
            )
        except Exception as exc:  # the revert is merged; report the tag failure
            result["tags_written"] = None
            fail(_after_merge(result, exc))
        registry = result_registry("reverted", result["version"])
        attach(result, push_promotion_metrics(settings, registry))
    emit(result)


class _AfterMergeError(RuntimeError):
    def __init__(self, message: str, document: dict[str, Any]) -> None:
        super().__init__(message)
        self.document = document


def _after_merge(document: dict[str, Any], exc: Exception) -> _AfterMergeError:
    return _AfterMergeError(
        f"revert pull request #{document['pr']} is merged, but the release tags could not be "
        f"written: {type(exc).__name__}: {exc}",
        document,
    )


@app.command("wait-rollout")
def wait_rollout_cmd(
    version: Annotated[int, typer.Option("--version", help="Model version being released.")],
    timeout: TimeoutOpt = None,
    merged_at: Annotated[
        str | None,
        typer.Option(
            "--merged-at",
            help="Merge time of the promotion pull request (ISO 8601, the merged_at field of "
            "wait-merge); gives mlops_promotion_rollout_seconds.",
        ),
    ] = None,
) -> None:
    """Watch the Rollout until VERSION is healthy or aborted; record the canary timeline."""
    from datetime import datetime

    from mlops_framework.common.config import Settings
    from mlops_framework.promotion.metrics import attach, rollout_registry
    from mlops_framework.promotion.rollout import wait_rollout

    merged_ts: float | None = None
    if merged_at is not None:
        try:
            merged_ts = datetime.fromisoformat(merged_at.replace("Z", "+00:00")).timestamp()
        except ValueError as exc:
            raise typer.BadParameter(str(exc), param_hint="--merged-at") from exc
    errors = expected_errors()
    settings = Settings()
    cfg = settings.promotion.rollout
    clock = _clock()
    try:
        result = wait_rollout(
            kube_client(clock),
            namespace=cfg.namespace,
            name=cfg.name,
            version=version,
            timeout=timeout if timeout is not None else cfg.timeout_seconds,
            poll=cfg.poll_seconds,
            clock=clock,
        )
    except errors as exc:
        fail(exc)
    end = clock.wall()
    seconds = round(end - merged_ts, 3) if merged_ts is not None else None
    result["rollout_seconds"] = seconds
    registry = rollout_registry(result["result"], result["steps"], seconds, now=end)
    attach(result, push_promotion_metrics(settings, registry))
    emit(result)
