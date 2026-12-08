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
) -> None:
    """Open the pull request that sets model.version to VERSION (or report already_deployed)."""
    from mlops_framework.common.config import Settings

    errors = expected_errors()
    settings = Settings()
    try:
        facts = _version_facts(settings, version)
        emit(promoter(settings).open(facts))
    except errors as exc:
        fail(exc)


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
    if mode not in (None, "auto", "manual"):
        raise typer.BadParameter("--mode must be auto or manual", param_hint="--mode")
    errors = expected_errors()
    try:
        p = promoter()
        chosen = mode or p.cfg.mode
        emit(p.wait_merge(pr, mode=chosen, timeout=timeout))  # type: ignore[arg-type]
    except errors as exc:
        fail(exc)


@app.command("revert")
def revert_cmd(
    pr: Annotated[int, typer.Option("--pr", help="The merged promotion pull request.")],
    timeout: TimeoutOpt = None,
) -> None:
    """Set model.version back to the version before promotion pull request PR and merge it."""
    errors = expected_errors()
    try:
        emit(promoter().revert(pr, timeout=timeout))
    except errors as exc:
        fail(exc)


@app.command("wait-rollout")
def wait_rollout_cmd(
    version: Annotated[int, typer.Option("--version", help="Model version being released.")],
    timeout: TimeoutOpt = None,
) -> None:
    """Watch the Rollout until VERSION is healthy or aborted; record the canary timeline."""
    from mlops_framework.common.config import Settings
    from mlops_framework.promotion.rollout import wait_rollout

    errors = expected_errors()
    cfg = Settings().promotion.rollout
    clock = _clock()
    try:
        emit(
            wait_rollout(
                kube_client(clock),
                namespace=cfg.namespace,
                name=cfg.name,
                version=version,
                timeout=timeout if timeout is not None else cfg.timeout_seconds,
                poll=cfg.poll_seconds,
                clock=clock,
            )
        )
    except errors as exc:
        fail(exc)
