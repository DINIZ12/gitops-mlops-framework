"""Set ``model.version`` in ``deploy/kind/model-api-values.yaml`` back through a pull request.

Brief D35: at the end of a loop run or an experiment, before the cluster is rebuilt or removed,
the values file on ``main`` must name a version that a new registry has again (normally 1).
With the operator's GitHub CLI (``gh``) the script

1. reads the head of ``main`` and the values file at that commit;
2. prints ``unchanged`` and stops when the file already holds the version;
3. creates the branch ``reset/model-v<N>`` from that commit and commits the file with only the
   value of ``model.version`` changed (every other byte kept, see
   :func:`mlops_framework.promotion.values.replace_int`);
4. opens a pull request, waits for the check ``CI result`` and squash-merges it;
5. prints one JSON document: pull request number, merge commit, previous and new version.

No attribution lines go into the commit message or the pull-request text. ``--dry-run`` prints
the commands and the changed line and runs nothing (the head of ``main`` and the file are then
read from the local checkout).

Usage (repository root)::

    uv run python scripts/reset_model_version.py --to 1
    uv run python scripts/reset_model_version.py --to 1 --dry-run
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = "DINIZ12/gitops-mlops-framework"
VALUES_PATH = "deploy/kind/model-api-values.yaml"
KEY = "model.version"
CHECK = "CI result"
BASE = "main"

Runner = Callable[[Sequence[str]], str]


class ResetError(RuntimeError):
    """The reset cannot go on; nothing after the failing step was done."""


@dataclass
class Plan:
    """What the reset changes."""

    repo: str
    head: str
    blob_sha: str | None
    previous: int
    new: int
    text: str
    new_text: str

    @property
    def branch(self) -> str:
        return f"reset/model-v{self.new}"

    @property
    def title(self) -> str:
        return f"Reset served model version to {self.new}"

    @property
    def body(self) -> str:
        return (
            f"Sets `{KEY}` in `{VALUES_PATH}` from {self.previous} back to {self.new} "
            "(brief D35: the values file names a version that a new registry has again). "
            "No other change."
        )


def changed_lines(old: str, new: str) -> list[dict[str, Any]]:
    """Lines that differ (number, old, new)."""
    return [
        {"line": i + 1, "old": a.rstrip("\r\n"), "new": b.rstrip("\r\n")}
        for i, (a, b) in enumerate(
            zip(old.splitlines(keepends=True), new.splitlines(keepends=True), strict=True)
        )
        if a != b
    ]


def edit(text: str, version: int) -> tuple[int, str]:
    """Previous version and the file with ``model.version`` = ``version``."""
    from mlops_framework.promotion.values import read_int, replace_int

    return read_int(text, KEY), replace_int(text, KEY, version)


def gh_runner(gh: str) -> Runner:
    """Runs ``gh`` with the arguments; stdout, or :class:`ResetError` with stderr."""

    def run(args: Sequence[str]) -> str:
        proc = subprocess.run(
            [gh, *args], capture_output=True, text=True, encoding="utf-8", check=False
        )
        if proc.returncode != 0:
            raise ResetError(f"gh {' '.join(args[:3])} ...: {proc.stderr.strip()[:500]}")
        return proc.stdout

    return run


def read_remote(run: Runner, repo: str) -> tuple[str, str, str]:
    """Head of ``main``, the values file there, and its blob sha."""
    head = run(["api", f"repos/{repo}/git/ref/heads/{BASE}", "--jq", ".object.sha"]).strip()
    body = json.loads(run(["api", f"repos/{repo}/contents/{VALUES_PATH}?ref={head}"]))
    text = base64.b64decode(body["content"]).decode("utf-8")
    return head, text, body["sha"]


def make_plan(repo: str, head: str, text: str, blob_sha: str | None, version: int) -> Plan:
    previous, new_text = edit(text, version)
    return Plan(repo, head, blob_sha, previous, version, text, new_text)


def commands(plan: Plan, pr: str = "<pr>") -> list[list[str]]:
    """The ``gh`` calls that create the branch, commit, open and merge the pull request."""
    content = base64.b64encode(plan.new_text.encode("utf-8")).decode("ascii")
    repo = plan.repo
    return [
        [
            "api",
            "-X",
            "POST",
            f"repos/{repo}/git/refs",
            "-f",
            f"ref=refs/heads/{plan.branch}",
            "-f",
            f"sha={plan.head}",
        ],
        [
            "api",
            "-X",
            "PUT",
            f"repos/{repo}/contents/{VALUES_PATH}",
            "-f",
            f"message={plan.title}",
            "-f",
            f"content={content}",
            "-f",
            f"sha={plan.blob_sha}",
            "-f",
            f"branch={plan.branch}",
        ],
        [
            "api",
            "-X",
            "POST",
            f"repos/{repo}/pulls",
            "-f",
            f"title={plan.title}",
            "-f",
            f"head={plan.branch}",
            "-f",
            f"base={BASE}",
            "-f",
            f"body={plan.body}",
        ],
        ["api", f"repos/{repo}/commits/{plan.branch}/check-runs?check_name=CI%20result"],
        [
            "pr",
            "merge",
            pr,
            "--repo",
            repo,
            "--squash",
            "--subject",
            f"{plan.title} (#{pr})",
            "--body",
            "",
        ],
        ["pr", "view", pr, "--repo", repo, "--json", "state,mergeCommit"],
    ]


def check_bucket(output: str) -> str | None:
    """``pass``/``fail``/``pending`` of the newest ``CI result`` run (``None``: none yet)."""
    try:
        runs = json.loads(output or "{}").get("check_runs") or []
    except (json.JSONDecodeError, AttributeError):
        return None
    runs = [r for r in runs if r.get("name") == CHECK]
    if not runs:
        return None
    newest = max(runs, key=lambda r: int(r.get("id") or 0))
    if newest.get("status") != "completed":
        return "pending"
    return "pass" if newest.get("conclusion") == "success" else "fail"


def execute(
    plan: Plan,
    run: Runner,
    *,
    timeout_s: float = 3600.0,
    poll_s: float = 15.0,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Branch, commit, pull request, wait for ``CI result``, squash-merge; the result."""
    create_ref, put_file, open_pr, *_ = commands(plan)
    run(create_ref)
    run(put_file)
    pr = str(json.loads(run(open_pr))["number"])
    _, _, _, checks, merge, view = commands(plan, pr)
    started = clock()
    while True:
        bucket = check_bucket(run(checks))
        if bucket == "pass":
            break
        if bucket == "fail":
            raise ResetError(f"check '{CHECK}' failed on pull request #{pr}; not merged")
        if clock() - started > timeout_s:
            raise ResetError(f"check '{CHECK}' not green after {timeout_s:.0f} s (#{pr})")
        sleep(poll_s)
    run(merge)
    state = json.loads(run(view))
    commit = (state.get("mergeCommit") or {}).get("oid")
    if state.get("state") != "MERGED" or not commit:
        raise ResetError(f"pull request #{pr} is {state.get('state')} after the merge")
    return {
        "status": "merged",
        "repo": plan.repo,
        "pull_request": int(pr),
        "branch": plan.branch,
        "merge_commit": commit,
        "previous_version": plan.previous,
        "new_version": plan.new,
        "base_commit": plan.head,
    }


def local_head() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", f"origin/{BASE}"], cwd=REPO_ROOT, capture_output=True, text=True
    )
    return proc.stdout.strip() or f"<head of {BASE}>"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--to", type=int, required=True, help="model version to set (an integer)")
    p.add_argument("--repo", default=DEFAULT_REPO, help=f"OWNER/REPO (default {DEFAULT_REPO})")
    p.add_argument("--dry-run", action="store_true", help="print the plan, change nothing")
    p.add_argument("--timeout", type=float, default=3600.0, help="seconds to wait for the check")
    p.add_argument("--poll", type=float, default=15.0, help="seconds between check polls")
    args = p.parse_args(argv)
    if args.to < 1:
        p.error("--to must be >= 1")
    return args


def main(
    argv: Sequence[str] | None = None,
    run: Runner | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Exit 0 (merged, unchanged or dry run), 1 (failed)."""
    args = parse_args(argv)
    try:
        if args.dry_run:
            text = (REPO_ROOT / VALUES_PATH).read_text(encoding="utf-8")
            plan = make_plan(args.repo, local_head(), text, "<blob sha>", args.to)
        else:
            if run is None:
                gh = shutil.which("gh")
                if gh is None:
                    raise ResetError("the GitHub CLI 'gh' is not on PATH")
                run = gh_runner(gh)
            head, text, blob = read_remote(run, args.repo)
            plan = make_plan(args.repo, head, text, blob, args.to)
        if plan.previous == plan.new:
            result: dict[str, Any] = {
                "status": "unchanged",
                "repo": plan.repo,
                "version": plan.new,
                "base_commit": plan.head,
            }
        elif args.dry_run:
            result = {
                "status": "dry_run",
                "previous_version": plan.previous,
                "new_version": plan.new,
                "changed_lines": changed_lines(plan.text, plan.new_text),
                "commands": [["gh", *c] for c in commands(plan)],
            }
        else:
            assert run is not None
            result = execute(plan, run, timeout_s=args.timeout, poll_s=args.poll, sleep=sleep)
    except (ResetError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
