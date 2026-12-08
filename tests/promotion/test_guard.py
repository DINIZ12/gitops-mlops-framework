"""M3-02: ``wait-merge`` merges only pull requests of this framework (both modes)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from mlops_framework.promotion.service import (
    Promoter,
    PromotionError,
    VersionFacts,
    machine_line,
)

VALUES = "deploy/kind/model-api-values.yaml"
FACTS = VersionFacts(version=3, aliases=("challenger",))


def merge_calls(fake: Any) -> list[str]:
    return [p for m, p, _ in fake.requests if m == "PUT" and p.endswith("/merge")]


def green_head(fake: Any, number: int) -> None:
    fake.set_check(fake.head_of(number), "completed", "success")


def foreign_pull(fake: Any, branch: str, files: dict[str, bytes], body: str = "") -> int:
    """A pull request that a person opened from ``branch``, with a green check."""
    fake.branches[branch] = fake.branches["main"]
    for path, content in files.items():
        fake.push(branch, path, content)
    resp = fake._create_pull({"head": branch, "base": "main", "title": "Change", "body": body})
    number = int(resp.body["number"])
    green_head(fake, number)
    return number


def refused(promoter: Promoter, number: int, match: str, mode: str = "auto") -> dict[str, Any]:
    with pytest.raises(PromotionError, match=match) as info:
        promoter.wait_merge(number, mode=mode, timeout=60)  # type: ignore[arg-type]
    document = info.value.document
    assert document["status"] == "refused"
    assert document["pr"] == number
    return document


@pytest.mark.parametrize("mode", ["auto", "manual"])
def test_unrelated_green_pull_request_is_not_merged(
    make_promoter: Callable[..., Promoter], fake_github: Any, mode: str
) -> None:
    number = foreign_pull(fake_github, "feature/x", {"src/mlops_framework/x.py": b"x = 1\n"})
    doc = refused(make_promoter(), number, "not a pull request of this framework", mode)
    assert doc["reason"] == "branch"
    assert merge_calls(fake_github) == []
    assert fake_github.pulls[number]["state"] == "open"
    assert fake_github.clock.sleeps == []  # refused before any waiting


def test_unrelated_pull_request_with_copied_machine_line_is_not_merged(
    make_promoter: Callable[..., Promoter], fake_github: Any
) -> None:
    body = machine_line("mlops-promotion", {"version": 3, "previous_version": 1})
    number = foreign_pull(fake_github, "promote/model-v3", {"src/x.py": b"x\n"}, body)
    doc = refused(make_promoter(), number, "changes files")
    assert doc["reason"] == "files"
    assert doc["files"] == ["src/x.py"]
    assert merge_calls(fake_github) == []


def test_promotion_branch_with_second_changed_file_is_not_merged(
    make_promoter: Callable[..., Promoter], fake_github: Any
) -> None:
    promoter = make_promoter()
    number = promoter.open(FACTS)["pr"]
    fake_github.push("promote/model-v3", "README.md", b"changed\n")
    green_head(fake_github, number)
    doc = refused(promoter, number, "changes files")
    assert doc["files"] == ["README.md", VALUES]
    assert merge_calls(fake_github) == []


def test_second_file_pushed_while_waiting_is_not_merged(
    make_promoter: Callable[..., Promoter], fake_github: Any
) -> None:
    """The check runs again right before the merge call, on the head that is merged."""
    promoter = make_promoter()
    number = promoter.open(FACTS)["pr"]

    def sneak(g: Any) -> None:
        g.push("promote/model-v3", "src/evil.py", b"x\n")
        green_head(g, number)

    fake_github.at(20, sneak)
    refused(promoter, number, "changes files")
    assert merge_calls(fake_github) == []
    assert fake_github.pulls[number]["state"] == "open"


def test_pull_request_against_other_base_is_not_merged(
    make_promoter: Callable[..., Promoter], fake_github: Any
) -> None:
    promoter = make_promoter()
    number = promoter.open(FACTS)["pr"]
    fake_github.branches["release"] = fake_github.branches["main"]
    fake_github.pulls[number]["base_ref"] = "release"
    green_head(fake_github, number)
    doc = refused(promoter, number, "base branch release")
    assert doc["reason"] == "base"
    assert merge_calls(fake_github) == []


def test_fork_head_is_not_merged(make_promoter: Callable[..., Promoter], fake_github: Any) -> None:
    promoter = make_promoter()
    number = promoter.open(FACTS)["pr"]
    fake_github.pulls[number]["head_repo"] = "someone/gitops-mlops-framework"
    green_head(fake_github, number)
    doc = refused(promoter, number, "someone/gitops-mlops-framework")
    assert doc["reason"] == "fork"
    assert merge_calls(fake_github) == []


def test_missing_machine_line_is_not_merged(
    make_promoter: Callable[..., Promoter], fake_github: Any
) -> None:
    promoter = make_promoter()
    number = promoter.open(FACTS)["pr"]
    fake_github.pulls[number]["body"] = "promote please"
    green_head(fake_github, number)
    doc = refused(promoter, number, "machine line")
    assert doc["reason"] == "machine_line"
    assert merge_calls(fake_github) == []


def test_pointer_pull_request_for_other_path_is_not_merged(
    make_promoter: Callable[..., Promoter], fake_github: Any
) -> None:
    body = machine_line("mlops-pointer", {"month": "2023-12", "md5": "d7df"})
    path = "data/raw/green/2023-11/green_tripdata_2023-11.parquet.dvc"  # another month
    number = foreign_pull(fake_github, "data/pointer-2023-12", {path: b"outs: []\n"}, body)
    refused(make_promoter(), number, "changes files")
    assert merge_calls(fake_github) == []


def test_three_framework_kinds_still_merge(
    make_promoter: Callable[..., Promoter], fake_github: Any
) -> None:
    promoter = make_promoter()
    number = promoter.open(FACTS)["pr"]
    green_head(fake_github, number)
    assert promoter.wait_merge(number, mode="auto", timeout=60)["merged"] is True
    fake_github.check_on_branch("revert/model-v3", "success")
    assert promoter.revert(number, timeout=120)["status"] == "reverted"
    pointer = b"outs:\n- md5: d7df\n  size: 1\n  hash: md5\n  path: x.parquet\n"
    fake_github.check_on_branch("data/pointer-2023-12", "success")
    assert promoter.publish_pointer("2023-12", pointer, md5="d7df")["status"] == "merged"
    files_calls = [p for m, p, _ in fake_github.requests if m == "GET" and p.endswith("/files")]
    assert len(files_calls) >= 6  # each kind checked at the start and before the merge


def test_pull_files_reads_every_page(
    make_promoter: Callable[..., Promoter], fake_github: Any
) -> None:
    files = {f"docs/f{i:03d}.md": b"x\n" for i in range(130)}
    number = foreign_pull(fake_github, "feature/many", files)
    names = make_promoter().gh.pull_files(number)
    assert len(names) == 130
    pages = [b for m, p, b in fake_github.requests if p.endswith("/files")]
    assert len(pages) == 2
