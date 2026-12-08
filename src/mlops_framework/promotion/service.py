"""Promotion, revert and DVC-pointer pull requests of the GitHub App (decisions D17, D22, D23).

Every change to Git is one file on one branch, one commit and one pull request into the base
branch. The App merges a pull request only when the required check (``CI result``) of its
head commit has completed with success, by squash and only if the head is still the commit
that was checked. In manual mode it never merges and waits for a person.

The functions return plain dictionaries: the command line prints them as one JSON document.
Expected outcomes (already deployed, merged, check failed, closed) are results; failures and
time-outs raise :class:`PromotionError` / :class:`WaitTimeout` with the document to print.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from mlops_framework.common.config import PromotionConfig
from mlops_framework.common.logging import get_logger
from mlops_framework.common.months import Month
from mlops_framework.common.storage import raw_filename
from mlops_framework.promotion.github import GitHubClient, PullRequest
from mlops_framework.promotion.values import read_int, replace_int

log = get_logger(__name__)

MergeMode = Literal["auto", "manual"]

PROMOTION_MARKER = "mlops-promotion"
REVERT_MARKER = "mlops-revert"
POINTER_MARKER = "mlops-pointer"


class PromotionError(RuntimeError):
    """A promotion step failed; ``document`` (if any) is printed as the command's result."""

    def __init__(self, message: str, document: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.document = dict(document) if document is not None else None


class WaitTimeout(PromotionError):
    """A wait ended without a result before its deadline."""


@dataclass
class Clock:
    """Time sources; tests replace them with a fake clock whose ``sleep`` advances time."""

    monotonic: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    wall: Callable[[], float] = time.time

    def utc(self) -> str:
        """Current wall-clock time, ISO 8601 UTC with seconds."""
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.wall()))


# --------------------------------------------------------------------------- machine lines
def machine_line(marker: str, data: Mapping[str, Any]) -> str:
    """``<marker>: <compact JSON>``, the line that scripts read back from a pull-request body."""
    return f"{marker}: {json.dumps(dict(data))}"


def parse_machine_line(body: str, marker: str = PROMOTION_MARKER) -> dict[str, Any] | None:
    """The JSON object of the last ``<marker>: {...}`` line of ``body``, or ``None``."""
    found = re.findall(rf"(?m)^{re.escape(marker)}: (\{{.*\}})\s*$", body or "")
    if not found:
        return None
    try:
        data = json.loads(found[-1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def pr_version(pr: PullRequest) -> int | None:
    """Model version named by the promotion or revert machine line of a pull request."""
    for marker in (PROMOTION_MARKER, REVERT_MARKER):
        data = parse_machine_line(pr.body, marker)
        if data is not None and isinstance(data.get("version"), int):
            return int(data["version"])
    return None


# --------------------------------------------------------------------------- registry facts
@dataclass(frozen=True)
class VersionFacts:
    """What the promotion pull request says about a registered version (values as stored)."""

    version: int
    run_id: str | None = None
    validation_month: str | None = None
    challenger_mae: str | None = None
    champion_mae: str | None = None
    champion_version: str | None = None
    baseline_mae: str | None = None
    gate_verdict: str | None = None
    aliases: tuple[str, ...] = field(default_factory=tuple)
    harness_fault: str | None = None


def version_facts(
    name: str, version: int, challenger_alias: str, client: Any = None
) -> VersionFacts:
    """Read a registered version and its training run; it must carry ``@challenger_alias``.

    The challenger and baseline MAE and the gate verdict are version tags; the champion's MAE
    on the same month and the champion version are a metric and a tag of the training run.
    """
    if client is None:
        from mlflow import MlflowClient

        client = MlflowClient()
    try:
        mv = client.get_model_version(name, str(version))
    except Exception as exc:
        if getattr(exc, "error_code", None) == "RESOURCE_DOES_NOT_EXIST":
            raise PromotionError(f"model {name} has no version {version}") from None
        raise
    aliases = tuple(sorted(mv.aliases or ()))
    if challenger_alias not in aliases:
        raise PromotionError(
            f"version {version} of {name} does not carry @{challenger_alias} "
            f"(aliases: {', '.join(aliases) or 'none'})"
        )
    tags = dict(mv.tags or {})
    metrics: dict[str, float] = {}
    run_tags: dict[str, str] = {}
    if mv.run_id:
        run = client.get_run(mv.run_id)
        metrics = dict(run.data.metrics or {})
        run_tags = dict(run.data.tags or {})

    def value(tag: str, metric: str) -> str | None:
        if tags.get(tag):
            return str(tags[tag])
        return repr(float(metrics[metric])) if metric in metrics else None

    champion_version = run_tags.get("champion_version")
    return VersionFacts(
        version=int(version),
        run_id=mv.run_id or None,
        validation_month=tags.get("validation_month"),
        challenger_mae=value("val_mae", "val_mae"),
        champion_mae=value("champion_val_mae", "champion_val_mae"),
        champion_version=None if champion_version in (None, "", "none") else champion_version,
        baseline_mae=value("b0_val_mae", "b0_val_mae"),
        gate_verdict=tags.get("gate_verdict"),
        aliases=aliases,
        harness_fault=tags.get("harness_fault") or None,
    )


# --------------------------------------------------------------------------- texts
def promotion_title(model_name: str, version: int) -> str:
    """Commit message and pull-request title of a promotion."""
    return f"Promote {model_name} to model version {version}"


def revert_title(model_name: str, version: int, restored: int) -> str:
    """Commit message and pull-request title of a revert."""
    return f"Revert {model_name} from model version {version} to {restored}"


def pointer_title(month: str) -> str:
    """Commit message and pull-request title of a DVC pointer change."""
    return f"Track raw data of {month} with DVC"


def promotion_body(
    facts: VersionFacts, previous: int, cfg: PromotionConfig, model_name: str
) -> str:
    """Pull-request body of a promotion, ending with the machine line."""

    def show(value: str | None) -> str:
        return value if value not in (None, "") else "not recorded"

    champion = (
        f"champion (version {facts.champion_version})" if facts.champion_version else "champion"
    )
    rows = [
        ("Model version", str(facts.version)),
        ("Training run", f"`{facts.run_id}`" if facts.run_id else "not recorded"),
        ("Validation month", show(facts.validation_month)),
        (f"Validation MAE, challenger (version {facts.version})", show(facts.challenger_mae)),
        (f"Validation MAE, {champion}", show(facts.champion_mae)),
        ("Validation MAE, baseline B0", show(facts.baseline_mae)),
        ("Gate verdict", show(facts.gate_verdict)),
        ("Previous version", str(previous)),
    ]
    table = "\n".join(["| Item | Value |", "|---|---|", *(f"| {k} | {v} |" for k, v in rows)])
    marker = machine_line(
        PROMOTION_MARKER, {"version": facts.version, "previous_version": previous}
    )
    fault = f"harness fault: {facts.harness_fault}\n\n" if facts.harness_fault else ""
    return (
        f"Sets `{cfg.values_key}` in `{cfg.values_file}` from {previous} to {facts.version}: "
        f"Argo CD then releases version {facts.version} of `{model_name}` as a canary.\n\n"
        f"{table}\n\n"
        f"{fault}"
        f"MAE values in minutes, as recorded in the model registry. The pull request is merged "
        f"when the check `{cfg.required_check}` passes (automatic mode) or by the owner "
        f"(manual-approval mode).\n\n"
        f"{marker}\n"
    )


def revert_body(
    version: int, restored: int, reverted_pr: int, cfg: PromotionConfig, model_name: str
) -> str:
    """Pull-request body of a revert, ending with the machine line."""
    data = {"version": version, "restored_version": restored, "reverted_pr": reverted_pr}
    return (
        f"Sets `{cfg.values_key}` in `{cfg.values_file}` back from {version} to {restored}: "
        f"the release of version {version} of `{model_name}` (pull request #{reverted_pr}) "
        f"is withdrawn and Argo CD returns the model API to version {restored}.\n\n"
        f"{machine_line(REVERT_MARKER, data)}\n"
    )


def pointer_body(month: str, path: str, md5: str, size: int | None, change: str) -> str:
    """Pull-request body of a DVC pointer change, ending with the machine line."""
    size_text = f" ({size} bytes)" if size is not None else ""
    return (
        f"{'Adds' if change == 'new' else 'Updates'} the DVC pointer `{path}` of the raw TLC "
        f"file of {month}: md5 `{md5}`{size_text}. The data itself is in the DVC remote "
        f"`s3://dvc-store`; Git holds only the pointer.\n\n"
        f"{machine_line(POINTER_MARKER, {'month': month, 'md5': md5})}\n"
    )


def pointer_repo_path(month: str | Month, dataset: str = "green") -> str:
    """Path of a month's DVC pointer in the repository."""
    m = Month.parse(month)
    return f"data/raw/{dataset}/{m}/{raw_filename(m, dataset)}.dvc"


def _is_pointer_path(path: str, month: str) -> bool:
    """``path`` is what ``publish-pointer`` writes for ``month`` (any dataset name)."""
    parts = path.split("/")
    if len(parts) != 5 or parts[:2] != ["data", "raw"]:
        return False
    try:
        return path == pointer_repo_path(month, parts[2])
    except (KeyError, ValueError):
        return False


# --------------------------------------------------------------------------- the promoter
class Promoter:
    """Opens, merges and reverts promotion pull requests through a :class:`GitHubClient`."""

    def __init__(
        self,
        gh: GitHubClient,
        cfg: PromotionConfig,
        *,
        model_name: str,
        clock: Clock | None = None,
    ) -> None:
        self.gh = gh
        self.cfg = cfg
        self.model_name = model_name
        self.clock = clock or Clock()

    # ---------------------------------------------------------------- shared steps
    def _base(self) -> str:
        sha = self.gh.branch_sha(self.cfg.base_branch)
        if sha is None:
            raise PromotionError(f"base branch {self.cfg.base_branch} not found")
        return sha

    def _values_at(self, ref: str) -> tuple[str, str, int]:
        """Text, blob SHA and current version of the values file at ``ref``."""
        found = self.gh.get_file(self.cfg.values_file, ref)
        if found is None:
            raise PromotionError(f"{self.cfg.values_file} not found at {ref}")
        text = found.content.decode("utf-8")
        return text, found.sha, read_int(text, self.cfg.values_key)

    def _propose(
        self,
        *,
        branch: str,
        path: str,
        content: bytes,
        base_sha: str,
        blob_sha: str | None,
        title: str,
        body: str,
    ) -> tuple[PullRequest, bool, bool]:
        """Branch, commit and pull request for one file; returns (pull request, reused, updated).

        A branch with an open pull request is kept: if its file differs from ``content`` (the
        base moved), ``content`` is committed on the branch; if its title or body differ from
        ``title``/``body`` (e.g. the machine line names another previous version), they are
        rewritten. Either change gives ``updated``; that pull request is returned. A branch
        without an open pull request is deleted and created again from ``base_sha``.
        """
        base = self.cfg.base_branch
        existing = self.gh.branch_sha(branch)
        if existing is not None:
            pr = self.gh.find_open_pull(branch, base)
            if pr is not None:
                updated = False
                current = self.gh.get_file(path, existing)
                if current is None or current.content != content:
                    commit = self.gh.put_file(
                        path,
                        branch=branch,
                        content=content,
                        message=title,
                        blob_sha=current.sha if current is not None else None,
                    )
                    log.info(
                        "updated %s on %s (%s) for pull request #%d",
                        path,
                        branch,
                        commit,
                        pr.number,
                    )
                    updated = True
                if pr.title != title or pr.body != body:
                    self.gh.update_pull(pr.number, title=title, body=body)
                    log.info("updated title and body of pull request #%d", pr.number)
                    updated = True
                if not updated:
                    log.info("reusing branch %s and pull request #%d", branch, pr.number)
                    return pr, True, False
                return self.gh.get_pull(pr.number), True, True
            log.info("branch %s has no open pull request; creating it again", branch)
            self.gh.delete_branch(branch)
        self.gh.create_branch(branch, base_sha)
        commit = self.gh.put_file(
            path, branch=branch, content=content, message=title, blob_sha=blob_sha
        )
        log.info("committed %s on %s (%s)", path, branch, commit)
        pr = self.gh.create_pull(title=title, head=branch, base=base, body=body)
        log.info("opened pull request #%d: %s", pr.number, pr.url)
        return pr, False, False

    # ---------------------------------------------------------------- open
    def open(self, facts: VersionFacts) -> dict[str, Any]:
        """Open (or reuse) the pull request that sets the served model version to ``facts``."""
        version = facts.version
        base_sha = self._base()
        text, blob_sha, previous = self._values_at(base_sha)
        common = {
            "version": version,
            "previous_version": previous,
            "base_sha": base_sha,
            "values_file": self.cfg.values_file,
        }
        if previous == version:
            log.info("%s already serves version %d", self.cfg.values_file, version)
            return {"status": "already_deployed", **common}
        content = replace_int(text, self.cfg.values_key, version).encode("utf-8")
        branch = f"{self.cfg.promotion_branch_prefix}{version}"
        pr, reused, updated = self._propose(
            branch=branch,
            path=self.cfg.values_file,
            content=content,
            base_sha=base_sha,
            blob_sha=blob_sha,
            title=promotion_title(self.model_name, version),
            body=promotion_body(facts, previous, self.cfg, self.model_name),
        )
        return {
            "status": "opened",
            "pr": pr.number,
            "url": pr.url,
            "branch": branch,
            "head_sha": pr.head_sha,
            "reused": reused,
            "updated": updated,
            **common,
        }

    # ---------------------------------------------------------------- wait-merge
    def wait_merge(
        self, number: int, *, mode: MergeMode = "auto", timeout: float | None = None
    ) -> dict[str, Any]:
        """Wait until pull request ``number`` is merged or closed (auto mode: merge it).

        Returns ``merged: true`` with ``merge_sha`` and ``merged_by``, or ``merged: false``
        with ``reason`` ``checks_failed`` (auto mode) or ``closed``. Raises
        :class:`WaitTimeout` when the deadline passes first.
        """
        if timeout is None:
            timeout = getattr(self.cfg.merge_timeout_seconds, mode)
        start = self.clock.monotonic()
        deadline = start + timeout
        check_doc: dict[str, Any] | None = None
        pr: PullRequest | None = None

        def document(**fields: Any) -> dict[str, Any]:
            assert pr is not None
            return {
                "pr": number,
                "version": pr_version(pr),
                "url": pr.url,
                "title": pr.title,
                "mode": mode,
                "head_sha": pr.head_sha,
                "check": check_doc,
                "waited_s": round(self.clock.monotonic() - start, 3),
                **fields,
            }

        pr = self.gh.get_pull(number)
        self.check_framework_pull(pr)  # before anything else, in both modes
        while True:
            pr = self.gh.get_pull(number)
            if pr.merged:
                self._delete_head(pr)
                return document(
                    merged=True,
                    reason=None,
                    merge_sha=pr.merge_commit_sha,
                    merged_by=pr.merged_by,
                    merged_at=pr.merged_at,
                )
            if pr.state == "closed":
                return document(merged=False, reason="closed", merge_sha=None, merged_by=None)
            if mode == "auto":
                check = self.gh.required_check(pr.head_sha, self.cfg.required_check)
                check_doc = {
                    "name": self.cfg.required_check,
                    "state": check.state,
                    "conclusion": check.conclusion,
                    "url": check.url,
                }
                if check.state == "failure":
                    return document(
                        merged=False, reason="checks_failed", merge_sha=None, merged_by=None
                    )
                if check.state == "success":
                    # Same check again, on the head that the merge call is pinned to.
                    latest = self.gh.get_pull(number)
                    self.check_framework_pull(latest)
                    if latest.head_sha != pr.head_sha:
                        log.warning(
                            "pull request #%d: head moved to %s; waiting for its check",
                            number,
                            latest.head_sha,
                        )
                        resp = None
                    else:
                        resp = self.gh.merge_pull(
                            number, title=f"{pr.title} (#{number})", sha=pr.head_sha
                        )
                    if resp is not None and resp.status == 200:
                        merged = self.gh.get_pull(number)
                        sha = (resp.body or {}).get("sha") or merged.merge_commit_sha
                        log.info("merged pull request #%d as %s", number, sha)
                        self._delete_head(merged)
                        return document(
                            merged=True,
                            reason=None,
                            merge_sha=sha,
                            merged_by=merged.merged_by,
                            merged_at=merged.merged_at,
                        )
                    if resp is not None:
                        log.warning(
                            "pull request #%d not merged yet (HTTP %d: %s)",
                            number,
                            resp.status,
                            resp.message,
                        )
            now = self.clock.monotonic()
            if now >= deadline:
                doc = document(merged=False, reason="timeout", merge_sha=None, merged_by=None)
                raise WaitTimeout(
                    f"pull request #{number} was neither merged nor closed within {timeout:g} s",
                    doc,
                )
            self.clock.sleep(min(self.cfg.poll_seconds, deadline - now))

    def _prefixes(self) -> dict[str, str]:
        """Branch prefix of each kind of pull request that the framework opens."""
        return {
            "promotion": self.cfg.promotion_branch_prefix,
            "revert": self.cfg.revert_branch_prefix,
            "pointer": self.cfg.pointer_branch_prefix,
        }

    def check_framework_pull(self, pr: PullRequest) -> str:
        """Refuse a pull request that this framework did not open; return its kind.

        Base branch = the configured one; head in the configured repository (no fork) on a
        branch with one of the framework's prefixes; the machine line of that kind in the
        body; changed files exactly the values file (promotion, revert) or the one DVC pointer
        of the month named by the machine line (pointer). Raises :class:`PromotionError` with
        ``status: "refused"`` and ``reason`` (``base``, ``fork``, ``branch``,
        ``machine_line``, ``files``).
        """

        def refuse(reason: str, detail: str, **extra: Any) -> PromotionError:
            return PromotionError(
                f"pull request #{pr.number} is not a pull request of this framework: {detail}; "
                f"refused, nothing merged",
                {"status": "refused", "pr": pr.number, "reason": reason, **extra},
            )

        if pr.base_ref != self.cfg.base_branch:
            raise refuse(
                "base", f"base branch {pr.base_ref}, not {self.cfg.base_branch}", base=pr.base_ref
            )
        repository = self.cfg.repository.casefold()
        if (pr.head_repo or "").casefold() != repository:
            raise refuse(
                "fork",
                f"head repository {pr.head_repo}, not {self.cfg.repository}",
                head_repo=pr.head_repo,
            )
        kind = next((k for k, p in self._prefixes().items() if pr.head_ref.startswith(p)), None)
        if kind is None:
            raise refuse("branch", f"head branch {pr.head_ref}", head_ref=pr.head_ref)
        marker = {"promotion": PROMOTION_MARKER, "revert": REVERT_MARKER}.get(kind, POINTER_MARKER)
        info = parse_machine_line(pr.body, marker)
        allowed: list[str] | None = None
        if info is not None and kind in ("promotion", "revert"):
            if isinstance(info.get("version"), int) and not isinstance(info["version"], bool):
                allowed = [self.cfg.values_file]
        elif info is not None:
            try:
                month = Month.parse(str(info.get("month")))
            except ValueError:
                month = None
            if month is not None:
                allowed = []  # filled from the changed file below
        if allowed is None:
            raise refuse("machine_line", f"no valid '{marker}:' machine line", kind=kind)
        files = self.gh.pull_files(pr.number)
        if kind == "pointer":
            allowed = [p for p in files if _is_pointer_path(p, str(month))][:1]
        if files != allowed:
            raise refuse(
                "files",
                f"changes files {files}, a {kind} pull request may change only "
                f"{allowed or 'the DVC pointer of its month'}",
                kind=kind,
                files=files,
            )
        return kind

    def _delete_head(self, pr: PullRequest) -> None:
        """Delete the merged head branch if it is one of the App's branches (best effort)."""
        if not pr.head_ref.startswith(tuple(self._prefixes().values())):
            return
        try:
            self.gh.delete_branch(pr.head_ref)
        except Exception as exc:  # a left-over branch is not a failure of the merge
            log.warning("could not delete branch %s: %s", pr.head_ref, exc)

    def _merge_or_fail(self, number: int, timeout: float | None, what: str) -> dict[str, Any]:
        result = self.wait_merge(number, mode="auto", timeout=timeout)
        if not result["merged"]:
            raise PromotionError(
                f"{what} pull request #{number} was not merged: {result['reason']}",
                {"status": "failed", **result},
            )
        return result

    # ---------------------------------------------------------------- finalize
    def merged_promotion(self, number: int, version: int) -> PullRequest:
        """Pull request ``number``, checked to be merged and to promote ``version``."""
        pr = self.gh.get_pull(number)
        if not pr.merged:
            raise PromotionError(f"pull request #{number} is not merged")
        info = parse_machine_line(pr.body, PROMOTION_MARKER)
        if info is None or info.get("version") != version:
            named = None if info is None else info.get("version")
            raise PromotionError(
                f"pull request #{number} promotes version {named}, not version {version}"
            )
        if not pr.merged_by:
            raise PromotionError(f"pull request #{number} names no merging user")
        return pr

    # ---------------------------------------------------------------- revert
    def revert(self, number: int, *, timeout: float | None = None) -> dict[str, Any]:
        """Set the served version back to the one before promotion pull request ``number``."""
        promoted = self.gh.get_pull(number)
        if not promoted.merged:
            raise PromotionError(f"pull request #{number} is not merged; nothing to revert")
        info = parse_machine_line(promoted.body, PROMOTION_MARKER)
        if info is None or not isinstance(info.get("version"), int):
            raise PromotionError(f"pull request #{number} has no '{PROMOTION_MARKER}:' line")
        version = int(info["version"])
        restored = info.get("previous_version")
        if isinstance(restored, bool) or not isinstance(restored, int):
            raise PromotionError(f"pull request #{number} records no previous version")
        base_sha = self._base()
        text, blob_sha, current = self._values_at(base_sha)
        if current != version:
            log.info("values file holds version %d, not %d: no revert needed", current, version)
            return {
                "status": "not_needed",
                "reverted_pr": number,
                "version": version,
                "restored_version": restored,
                "current_version": current,
                "base_sha": base_sha,
            }
        content = replace_int(text, self.cfg.values_key, restored).encode("utf-8")
        pr, reused, updated = self._propose(
            branch=f"{self.cfg.revert_branch_prefix}{version}",
            path=self.cfg.values_file,
            content=content,
            base_sha=base_sha,
            blob_sha=blob_sha,
            title=revert_title(self.model_name, version, restored),
            body=revert_body(version, restored, number, self.cfg, self.model_name),
        )
        merged = self._merge_or_fail(pr.number, timeout, "revert")
        return {
            "status": "reverted",
            "pr": pr.number,
            "url": pr.url,
            "merge_sha": merged["merge_sha"],
            "merged_by": merged["merged_by"],
            "version": version,
            "restored_version": restored,
            "reverted_pr": number,
            "reused": reused,
            "updated": updated,
        }

    # ---------------------------------------------------------------- DVC pointer
    def publish_pointer(
        self,
        month: str | Month,
        pointer: bytes,
        *,
        md5: str,
        size: int | None = None,
        dataset: str = "green",
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Bring the month's DVC pointer into the base branch if it is new or changed."""
        m = str(Month.parse(month))
        path = pointer_repo_path(m, dataset)
        base_sha = self._base()
        existing = self.gh.get_file(path, base_sha)
        common = {"month": m, "path": path, "md5": md5, "base_sha": base_sha}
        if existing is not None and existing.content == pointer:
            log.info("%s is unchanged in %s", path, self.cfg.base_branch)
            return {"status": "unchanged", **common}
        change = "new" if existing is None else "updated"
        title = pointer_title(m)
        pr, reused, updated = self._propose(
            branch=f"{self.cfg.pointer_branch_prefix}{m}",
            path=path,
            content=pointer,
            base_sha=base_sha,
            blob_sha=existing.sha if existing is not None else None,
            title=title,
            body=pointer_body(m, path, md5, size, change),
        )
        merged = self._merge_or_fail(pr.number, timeout, "pointer")
        return {
            "status": "merged",
            "change": change,
            "pr": pr.number,
            "url": pr.url,
            "merge_sha": merged["merge_sha"],
            "merged_by": merged["merged_by"],
            "reused": reused,
            "updated": updated,
            **common,
        }
