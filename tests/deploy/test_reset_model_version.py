"""scripts/reset_model_version.py with a fake ``gh`` runner (offline, no GitHub call)."""

from __future__ import annotations

import base64
import importlib.util
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

import pytest

from mlops_framework.promotion.values import read_int, replace_int

REPO = Path(__file__).resolve().parents[2]
RAW_VALUES = (REPO / "deploy" / "kind" / "model-api-values.yaml").read_text(encoding="utf-8")
# The version deployed on disk (any integer >= 1) and the same file normalised to version 1.
DISK_VERSION = read_int(RAW_VALUES, "model.version")
VALUES = replace_int(RAW_VALUES, "model.version", 1)
HEAD = "a" * 40


@pytest.fixture(scope="module")
def rmv() -> ModuleType:
    path = REPO / "scripts" / "reset_model_version.py"
    spec = importlib.util.spec_from_file_location("_deploy_reset_model_version", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _with_version(version: int) -> str:
    return replace_int(VALUES, "model.version", version)


class FakeGh:
    """Answers the ``gh`` calls of the script; records them."""

    def __init__(self, text: str, checks: Sequence[str] = ("pending", "success")) -> None:
        self.text = text
        self.calls: list[list[str]] = []
        self.checks = list(checks)
        self.committed: str | None = None

    def __call__(self, args: Sequence[str]) -> str:
        args = list(args)
        self.calls.append(args)
        if args[:2] == ["api", "repos/o/r/git/ref/heads/main"]:
            return HEAD + "\n"
        if args[1].startswith("repos/o/r/contents/") and len(args) == 2:
            content = base64.b64encode(self.text.encode()).decode()
            return json.dumps({"content": content, "sha": "blob1"})
        if args[:3] == ["api", "-X", "PUT"]:
            field = next(a for a in args if a.startswith("content="))
            self.committed = base64.b64decode(field.removeprefix("content=")).decode()
            return "{}"
        if args[:3] == ["api", "-X", "POST"] and args[3].endswith("/pulls"):
            return json.dumps({"number": 42})
        if args[:3] == ["api", "-X", "POST"]:
            return "{}"
        if "check-runs" in args[1]:
            state = self.checks.pop(0) if self.checks else "success"
            if state == "none":
                return json.dumps({"check_runs": []})
            if state == "pending":
                run = {"id": 1, "name": "CI result", "status": "in_progress", "conclusion": None}
            else:
                run = {"id": 2, "name": "CI result", "status": "completed", "conclusion": state}
            return json.dumps({"check_runs": [run, {"id": 9, "name": "other", "status": "queued"}]})
        if args[:2] == ["pr", "merge"]:
            return ""
        if args[:2] == ["pr", "view"]:
            return json.dumps({"state": "MERGED", "mergeCommit": {"oid": "b" * 40}})
        raise AssertionError(args)


def test_reset_merges_and_changes_only_the_version(
    rmv: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    gh = FakeGh(_with_version(3), checks=["none", "pending", "success"])
    code = rmv.main(["--to", "1", "--repo", "o/r", "--poll", "0"], run=gh, sleep=lambda s: None)
    assert code == 0
    result = json.loads(capsys.readouterr().out)
    assert result == {
        "status": "merged",
        "repo": "o/r",
        "pull_request": 42,
        "branch": "reset/model-v1",
        "merge_commit": "b" * 40,
        "previous_version": 3,
        "new_version": 1,
        "base_commit": HEAD,
    }
    assert gh.committed == VALUES  # every other byte kept
    kinds = [c[:3] if c[0] == "api" else c[:2] for c in gh.calls]
    assert kinds == [
        ["api", "repos/o/r/git/ref/heads/main", "--jq"],
        ["api", f"repos/o/r/contents/deploy/kind/model-api-values.yaml?ref={HEAD}"],
        ["api", "-X", "POST"],
        ["api", "-X", "PUT"],
        ["api", "-X", "POST"],
        ["api", "repos/o/r/commits/reset/model-v1/check-runs?check_name=CI%20result"],
        ["api", "repos/o/r/commits/reset/model-v1/check-runs?check_name=CI%20result"],
        ["api", "repos/o/r/commits/reset/model-v1/check-runs?check_name=CI%20result"],
        ["pr", "merge"],
        ["pr", "view"],
    ]
    assert f"sha={HEAD}" in gh.calls[2]
    assert "ref=refs/heads/reset/model-v1" in gh.calls[2]
    assert "--squash" in gh.calls[8]
    text = json.dumps(gh.calls).lower()
    for marker in ("co-authored", "claude", "generated with"):
        assert marker not in text


def test_unchanged_does_nothing(rmv: ModuleType, capsys: pytest.CaptureFixture[str]) -> None:
    gh = FakeGh(VALUES)
    assert rmv.main(["--to", "1", "--repo", "o/r"], run=gh) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "unchanged"
    assert len(gh.calls) == 2  # only reads


def test_failed_check_is_not_merged(rmv: ModuleType, capsys: pytest.CaptureFixture[str]) -> None:
    gh = FakeGh(_with_version(2), checks=["failure"])
    assert rmv.main(["--to", "1", "--repo", "o/r"], run=gh, sleep=lambda s: None) == 1
    assert not any(c[:2] == ["pr", "merge"] for c in gh.calls)
    assert "failed" in capsys.readouterr().err


def test_check_timeout(rmv: ModuleType) -> None:
    gh = FakeGh(_with_version(2), checks=["pending"] * 10)
    assert (
        rmv.main(
            ["--to", "1", "--repo", "o/r", "--timeout", "0", "--poll", "0"],
            run=gh,
            sleep=lambda s: None,
        )
        == 1
    )


def test_dry_run_prints_commands_and_line(
    rmv: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    assert DISK_VERSION >= 1
    target = DISK_VERSION + 4  # always differs from the version on disk
    assert rmv.main(["--to", str(target), "--dry-run"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "dry_run"
    assert result["changed_lines"] == [
        {
            "line": result["changed_lines"][0]["line"],
            "old": f"  version: {DISK_VERSION}",
            "new": f"  version: {target}",
        }
    ]
    assert all(c[0] == "gh" for c in result["commands"])


def test_edit_refuses_a_non_integer(rmv: ModuleType) -> None:
    broken = VALUES.replace("\n  version: 1\n", "\n  version: champion\n")
    assert broken != VALUES
    with pytest.raises(ValueError, match=r"not an integer"):
        rmv.edit(broken, 1)
    assert rmv.check_bucket("not json") is None
