"""open / wait-merge / revert / publish-pointer against the fake GitHub API."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from mlops_framework.promotion.service import (
    POINTER_MARKER,
    PROMOTION_MARKER,
    REVERT_MARKER,
    Promoter,
    PromotionError,
    VersionFacts,
    WaitTimeout,
    machine_line,
    parse_machine_line,
    pointer_repo_path,
    version_facts,
)

VALUES = "deploy/kind/model-api-values.yaml"
FACTS = VersionFacts(
    version=3,
    run_id="0123456789abcdef",
    validation_month="2024-02",
    challenger_mae="2.5017",
    champion_mae="2.6687",
    champion_version="1",
    baseline_mae="3.1",
    gate_verdict="pass",
    aliases=("challenger",),
)
ATTRIBUTION = ("co-authored-by", "generated with", "claude", "anthropic", "session")


def assert_no_attribution(*texts: str) -> None:
    for text in texts:
        lowered = text.lower()
        assert not any(word in lowered for word in ATTRIBUTION), text


def values_version(fake: Any, ref: str = "main") -> int:
    return yaml.safe_load(fake.file_at(ref, VALUES))["model"]["version"]


def green(number: int) -> Callable[[Any], None]:
    return lambda g: g.set_check(g.head_of(number), "completed", "success")


# --------------------------------------------------------------------------- machine line
def test_machine_line_round_trip() -> None:
    line = machine_line(PROMOTION_MARKER, {"version": 7, "previous_version": 6})
    assert line == 'mlops-promotion: {"version": 7, "previous_version": 6}'
    body = f"text\n\n{line}\n"
    assert parse_machine_line(body) == {"version": 7, "previous_version": 6}
    assert parse_machine_line("no line here") is None
    assert parse_machine_line("mlops-promotion: {broken\n") is None
    assert parse_machine_line("mlops-promotion: [1]\n") is None
    assert parse_machine_line(f'{REVERT_MARKER}: {{"version": 2}}', REVERT_MARKER) == {"version": 2}


def test_pointer_repo_path() -> None:
    assert (
        pointer_repo_path("2024-01") == "data/raw/green/2024-01/green_tripdata_2024-01.parquet.dvc"
    )


# --------------------------------------------------------------------------- open
def test_open_clean_run(make_promoter: Callable[..., Promoter], fake_github: Any) -> None:
    base = fake_github.branches["main"]
    result = make_promoter().open(FACTS)
    assert result["status"] == "opened"
    assert result["version"] == 3
    assert result["previous_version"] == 1
    assert result["branch"] == "promote/model-v3"
    assert result["base_sha"] == base
    assert result["reused"] is False
    pr = fake_github.pull(result["pr"])
    assert result["head_sha"] == fake_github.branches["promote/model-v3"] == pr["head_sha"]
    assert pr["title"] == "Promote nyc-green-duration to model version 3"
    assert fake_github.messages[result["head_sha"]] == pr["title"]
    body = pr["body"]
    for text in (
        "0123456789abcdef",
        "2024-02",
        "2.5017",
        "2.6687",
        "3.1",
        "pass",
        "champion (version 1)",
        "| Previous version | 1 |",
        "`CI result`",
    ):
        assert text in body
    assert body.rstrip().endswith('mlops-promotion: {"version": 3, "previous_version": 1}')
    assert parse_machine_line(body) == {"version": 3, "previous_version": 1}
    assert_no_attribution(pr["title"], body)
    # only the values file changed, and only its version line
    head_files = fake_github.commits[result["head_sha"]]
    base_files = fake_github.commits[base]
    assert {k for k in head_files if head_files[k] != base_files.get(k)} == {VALUES}
    assert head_files[VALUES] == base_files[VALUES].replace(b"  version: 1\n", b"  version: 3\n")
    assert fake_github.branches["main"] == base  # main untouched


def test_open_already_deployed(make_promoter: Callable[..., Promoter], fake_github: Any) -> None:
    fake_github.push(
        "main", VALUES, fake_github.file_at("main", VALUES).replace(b"version: 1", b"version: 3")
    )
    result = make_promoter().open(FACTS)
    assert result["status"] == "already_deployed"
    assert result["version"] == result["previous_version"] == 3
    assert not [r for r in fake_github.requests if r[0] in ("POST", "PUT") and "/repos/" in r[1]]
    assert set(fake_github.branches) == {"main"}


def test_open_reuses_branch_with_open_pull_request(
    make_promoter: Callable[..., Promoter], fake_github: Any
) -> None:
    first = make_promoter().open(FACTS)
    commits = len(fake_github.commits)
    again = make_promoter().open(FACTS)
    assert again["pr"] == first["pr"]
    assert again["reused"] is True
    assert again["head_sha"] == first["head_sha"]
    assert len(fake_github.commits) == commits
    assert len(fake_github.pulls) == 1


def test_open_recreates_branch_without_open_pull_request(
    make_promoter: Callable[..., Promoter], fake_github: Any
) -> None:
    first = make_promoter().open(FACTS)
    fake_github.close_pull(first["pr"])
    old_head = fake_github.branches["promote/model-v3"]
    moved = fake_github.push("main", "README.md", b"moved\n")
    again = make_promoter().open(FACTS)
    assert again["pr"] != first["pr"]
    assert again["reused"] is False
    assert again["updated"] is False
    head = fake_github.branches["promote/model-v3"]
    assert head != old_head
    assert fake_github.parents[head] == moved  # created again from the base head
    assert fake_github.pull(again["pr"])["state"] == "open"


def test_open_recreates_stale_branch_with_other_content(
    make_promoter: Callable[..., Promoter], fake_github: Any
) -> None:
    fake_github.branches["promote/model-v3"] = fake_github.branches["main"]
    fake_github.push("promote/model-v3", VALUES, b"model:\n  version: 99\n")
    result = make_promoter().open(FACTS)
    assert result["reused"] is False
    assert values_version(fake_github, "promote/model-v3") == 3


def test_open_updates_open_pull_request_when_base_moved(
    make_promoter: Callable[..., Promoter], fake_github: Any
) -> None:
    first = make_promoter().open(FACTS)
    base_values = fake_github.file_at("main", VALUES)
    fake_github.push("main", VALUES, base_values + b"# moved\n")
    again = make_promoter().open(FACTS)
    assert again["pr"] == first["pr"]
    assert again["reused"] is True
    assert again["updated"] is True
    branch_values = fake_github.file_at("promote/model-v3", VALUES)
    assert branch_values.endswith(b"# moved\n")
    assert values_version(fake_github, "promote/model-v3") == 3
    unchanged = make_promoter().open(FACTS)
    assert unchanged["pr"] == first["pr"]
    assert (unchanged["reused"], unchanged["updated"]) == (True, False)


def test_open_needs_values_file(make_promoter: Callable[..., Promoter], fake_github: Any) -> None:
    del fake_github.commits[fake_github.branches["main"]][VALUES]
    with pytest.raises(PromotionError, match="not found"):
        make_promoter().open(FACTS)
    fake_github.branches.pop("main")
    with pytest.raises(PromotionError, match="base branch main not found"):
        make_promoter().open(FACTS)


# --------------------------------------------------------------------------- wait-merge
def test_wait_merge_auto_pending_then_success(
    make_promoter: Callable[..., Promoter], fake_github: Any, fake_clock: Any
) -> None:
    promoter = make_promoter()
    pr = promoter.open(FACTS)["pr"]
    fake_github.set_check(fake_github.head_of(pr), "queued")
    fake_github.at(40, green(pr))
    result = promoter.wait_merge(pr, mode="auto", timeout=600)
    assert result["merged"] is True
    assert result["reason"] is None
    assert result["merged_by"] == fake_github.bot
    assert result["merge_sha"] == fake_github.branches["main"]
    assert fake_github.messages[result["merge_sha"]] == (
        f"Promote nyc-green-duration to model version 3 (#{pr})"
    )
    assert result["check"]["state"] == "success"
    assert values_version(fake_github) == 3
    assert "promote/model-v3" not in fake_github.branches  # head branch deleted
    assert fake_clock.sleeps == [15.0, 15.0, 15.0]
    merge_call = next(b for m, p, b in fake_github.requests if p.endswith("/merge"))
    assert merge_call == {
        "merge_method": "squash",
        "commit_title": f"{result['title']} (#{pr})",
        "sha": result["head_sha"],
    }


def test_wait_merge_auto_check_failure(
    make_promoter: Callable[..., Promoter], fake_github: Any
) -> None:
    promoter = make_promoter()
    pr = promoter.open(FACTS)["pr"]
    fake_github.set_check(fake_github.head_of(pr), "completed", "failure")
    result = promoter.wait_merge(pr, mode="auto")
    assert result["merged"] is False
    assert result["reason"] == "checks_failed"
    assert result["check"]["conclusion"] == "failure"
    assert values_version(fake_github) == 1
    assert not [r for r in fake_github.requests if r[1].endswith("/merge")]


def test_wait_merge_closed_by_person(
    make_promoter: Callable[..., Promoter], fake_github: Any
) -> None:
    promoter = make_promoter()
    pr = promoter.open(FACTS)["pr"]
    fake_github.at(20, lambda g: g.close_pull(pr))
    for mode in ("auto", "manual"):
        result = promoter.wait_merge(pr, mode=mode, timeout=100)
        assert result["merged"] is False
        assert result["reason"] == "closed"


def test_wait_merge_manual_merged_by_person(
    make_promoter: Callable[..., Promoter], fake_github: Any
) -> None:
    promoter = make_promoter()
    pr = promoter.open(FACTS)["pr"]
    green(pr)(fake_github)  # a green check is not enough in manual mode
    fake_github.at(3000, lambda g: g.merge_by_person(pr, "DINIZ12"))
    result = promoter.wait_merge(pr, mode="manual", timeout=86400)
    assert result["merged"] is True
    assert result["merged_by"] == "DINIZ12"
    assert result["check"] is None
    assert not [r for r in fake_github.requests if r[1].endswith("/merge")]
    assert not [r for r in fake_github.requests if "check-runs" in r[1]]
    assert values_version(fake_github) == 3


def test_wait_merge_timeout(
    make_promoter: Callable[..., Promoter], fake_github: Any, fake_clock: Any
) -> None:
    promoter = make_promoter()
    pr = promoter.open(FACTS)["pr"]
    with pytest.raises(WaitTimeout) as info:
        promoter.wait_merge(pr, mode="auto", timeout=50)
    doc = info.value.document
    assert doc is not None
    assert doc["reason"] == "timeout"
    assert doc["merged"] is False
    assert doc["check"]["state"] == "pending"
    assert fake_clock.t == pytest.approx(50)
    assert fake_clock.sleeps[-1] == pytest.approx(5)  # never sleeps past the deadline


def test_wait_merge_default_timeouts_come_from_config(
    make_promoter: Callable[..., Promoter], fake_github: Any, fake_clock: Any
) -> None:
    promoter = make_promoter(poll_seconds=900.0)
    pr = promoter.open(FACTS)["pr"]
    with pytest.raises(WaitTimeout):
        promoter.wait_merge(pr, mode="auto")
    assert fake_clock.t == pytest.approx(3600)
    fake_clock.t = 0.0
    with pytest.raises(WaitTimeout):
        promoter.wait_merge(pr, mode="manual")
    assert fake_clock.t == pytest.approx(86400)


def test_wait_merge_retries_api_errors_and_not_mergeable(
    make_promoter: Callable[..., Promoter], fake_github: Any
) -> None:
    promoter = make_promoter()
    pr = promoter.open(FACTS)["pr"]
    green(pr)(fake_github)
    fake_github.inject("GET", rf"/pulls/{pr}$", status=503)
    fake_github.inject(
        "PUT", rf"/pulls/{pr}/merge$", status=405, body={"message": "Base branch was modified"}
    )
    result = promoter.wait_merge(pr, mode="auto", timeout=600)
    assert result["merged"] is True
    assert len([r for r in fake_github.requests if r[1].endswith("/merge")]) == 2


def test_wait_merge_head_moved_after_check(
    make_promoter: Callable[..., Promoter], fake_github: Any
) -> None:
    promoter = make_promoter()
    pr = promoter.open(FACTS)["pr"]
    green(pr)(fake_github)
    # someone pushes to the branch between the check read and the merge: 409, then the new
    # head has no green check yet, then it gets one
    fake_github.inject(
        "PUT", rf"/pulls/{pr}/merge$", status=409, body={"message": "Head branch was modified"}
    )
    result = promoter.wait_merge(pr, mode="auto", timeout=600)
    assert result["merged"] is True


def test_wait_merge_on_a_merged_pull_request_returns_at_once(
    make_promoter: Callable[..., Promoter], fake_github: Any, fake_clock: Any
) -> None:
    promoter = make_promoter()
    pr = promoter.open(FACTS)["pr"]
    fake_github.merge_by_person(pr)
    result = promoter.wait_merge(pr, mode="auto")
    assert result["merged"] is True
    assert fake_clock.sleeps == []


# --------------------------------------------------------------------------- revert
def promote_and_merge(promoter: Promoter, fake: Any) -> int:
    pr = promoter.open(FACTS)["pr"]
    green(pr)(fake)
    assert promoter.wait_merge(pr, mode="auto")["merged"]
    return pr


def test_revert_restores_previous_version(
    make_promoter: Callable[..., Promoter], fake_github: Any
) -> None:
    promoter = make_promoter()
    promoted = promote_and_merge(promoter, fake_github)
    before = fake_github.file_at("main", VALUES)
    fake_github.check_on_branch("revert/model-v3", "success")
    result = promoter.revert(promoted, timeout=600)
    assert result["status"] == "reverted"
    assert result["version"] == 3
    assert result["restored_version"] == 1
    assert result["reverted_pr"] == promoted
    assert result["pr"] != promoted
    assert result["merge_sha"] == fake_github.branches["main"]
    assert values_version(fake_github) == 1
    assert fake_github.file_at("main", VALUES) == before.replace(b"version: 3", b"version: 1")
    pr = fake_github.pull(result["pr"])
    assert pr["title"] == "Revert nyc-green-duration from model version 3 to 1"
    assert parse_machine_line(pr["body"], REVERT_MARKER) == {
        "version": 3,
        "restored_version": 1,
        "reverted_pr": promoted,
    }
    assert_no_attribution(pr["title"], pr["body"])


def test_revert_not_needed(make_promoter: Callable[..., Promoter], fake_github: Any) -> None:
    promoter = make_promoter()
    promoted = promote_and_merge(promoter, fake_github)
    fake_github.push(
        "main", VALUES, fake_github.file_at("main", VALUES).replace(b"version: 3", b"version: 4")
    )
    commits = len(fake_github.commits)
    result = promoter.revert(promoted)
    assert result == {
        "status": "not_needed",
        "reverted_pr": promoted,
        "version": 3,
        "restored_version": 1,
        "current_version": 4,
        "base_sha": fake_github.branches["main"],
    }
    assert len(fake_github.commits) == commits


def test_revert_refusals(make_promoter: Callable[..., Promoter], fake_github: Any) -> None:
    promoter = make_promoter()
    pr = promoter.open(FACTS)["pr"]
    with pytest.raises(PromotionError, match="not merged"):
        promoter.revert(pr)
    fake_github.pulls[pr]["body"] = "no machine line"
    fake_github.merge_by_person(pr)
    with pytest.raises(PromotionError, match="no 'mlops-promotion:' line"):
        promoter.revert(pr)
    fake_github.pulls[pr]["body"] = 'mlops-promotion: {"version": 3}'
    with pytest.raises(PromotionError, match="no previous version"):
        promoter.revert(pr)


def test_revert_with_failing_check_is_an_error(
    make_promoter: Callable[..., Promoter], fake_github: Any
) -> None:
    promoter = make_promoter()
    promoted = promote_and_merge(promoter, fake_github)
    fake_github.check_on_branch("revert/model-v3", "failure")
    with pytest.raises(PromotionError, match="was not merged: checks_failed") as info:
        promoter.revert(promoted)
    assert info.value.document["reason"] == "checks_failed"
    assert values_version(fake_github) == 3


# --------------------------------------------------------------------------- pointer
POINTER = (
    b"outs:\n- md5: d7df327688000f2d098dee038bc3fb67\n  size: 1522951\n  hash: md5\n"
    b"  path: green_tripdata_2023-12.parquet\n"
)
POINTER_PATH = "data/raw/green/2023-12/green_tripdata_2023-12.parquet.dvc"


def test_pointer_unchanged(make_promoter: Callable[..., Promoter], fake_github: Any) -> None:
    fake_github.push("main", POINTER_PATH, POINTER)
    result = make_promoter().publish_pointer("2023-12", POINTER, md5="d7df", size=1522951)
    assert result["status"] == "unchanged"
    assert result["path"] == POINTER_PATH
    assert set(fake_github.branches) == {"main"}


@pytest.mark.parametrize("change", ["new", "updated"])
def test_pointer_new_or_different_is_merged(
    make_promoter: Callable[..., Promoter], fake_github: Any, change: str
) -> None:
    if change == "updated":
        fake_github.push("main", POINTER_PATH, POINTER.replace(b"d7df", b"0000"))
    fake_github.check_on_branch("data/pointer-2023-12", "success")
    result = make_promoter().publish_pointer(
        "2023-12", POINTER, md5="d7df327688000f2d098dee038bc3fb67", size=1522951
    )
    assert result["status"] == "merged"
    assert result["change"] == change
    assert fake_github.file_at("main", POINTER_PATH) == POINTER
    pr = fake_github.pull(result["pr"])
    assert pr["title"] == "Track raw data of 2023-12 with DVC"
    assert fake_github.messages[result["merge_sha"]] == f"{pr['title']} (#{result['pr']})"
    assert parse_machine_line(pr["body"], POINTER_MARKER) == {
        "month": "2023-12",
        "md5": "d7df327688000f2d098dee038bc3fb67",
    }
    assert ("Adds" if change == "new" else "Updates") in pr["body"]
    assert_no_attribution(pr["title"], pr["body"])


def test_pointer_failed_check_closed_and_timeout_are_errors(
    make_promoter: Callable[..., Promoter], fake_github: Any
) -> None:
    promoter = make_promoter()
    fake_github.check_on_branch("data/pointer-2023-12", "failure")
    with pytest.raises(PromotionError, match="checks_failed"):
        promoter.publish_pointer("2023-12", POINTER, md5="d7df")
    pr = next(iter(fake_github.pulls))
    fake_github.close_pull(pr)
    fake_github.checks.clear()
    # the branch is created again with a new pull request, which a person then closes
    fake_github.at(fake_github.clock.t + 1, lambda g: g.close_pull(max(g.pulls)))
    with pytest.raises(PromotionError, match="closed"):
        promoter.publish_pointer("2023-12", POINTER, md5="d7df", timeout=100)
    with pytest.raises(WaitTimeout):
        promoter.publish_pointer("2023-12", POINTER, md5="d7df", timeout=30)


# --------------------------------------------------------------------------- registry facts
class FakeMlflowError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.error_code = code


class FakeRegistry:
    def __init__(self, versions: dict[str, Any], runs: dict[str, Any]) -> None:
        self.versions, self.runs = versions, runs

    def get_model_version(self, name: str, version: str) -> Any:
        if version not in self.versions:
            raise FakeMlflowError("RESOURCE_DOES_NOT_EXIST")
        return self.versions[version]

    def get_run(self, run_id: str) -> Any:
        return self.runs[run_id]


def test_version_facts_from_registry() -> None:
    mv = SimpleNamespace(
        version=3,
        aliases=["challenger"],
        run_id="r1",
        tags={
            "val_mae": "2.5",
            "b0_val_mae": "3.25",
            "gate_verdict": "pass",
            "validation_month": "2024-02",
        },
    )
    run = SimpleNamespace(
        data=SimpleNamespace(
            metrics={"champion_val_mae": 2.75, "val_mae": 2.5}, tags={"champion_version": "1"}
        )
    )
    facts = version_facts("m", 3, "challenger", FakeRegistry({"3": mv}, {"r1": run}))
    assert facts == VersionFacts(
        version=3,
        run_id="r1",
        validation_month="2024-02",
        challenger_mae="2.5",
        champion_mae="2.75",
        champion_version="1",
        baseline_mae="3.25",
        gate_verdict="pass",
        aliases=("challenger",),
    )
    no_champion = SimpleNamespace(
        data=SimpleNamespace(metrics={}, tags={"champion_version": "none"})
    )
    facts = version_facts("m", 3, "challenger", FakeRegistry({"3": mv}, {"r1": no_champion}))
    assert facts.champion_mae is None
    assert facts.champion_version is None


def test_version_facts_refusals() -> None:
    plain = SimpleNamespace(version=2, aliases=["champion"], run_id=None, tags={})
    registry = FakeRegistry({"2": plain}, {})
    with pytest.raises(PromotionError, match="has no version 5"):
        version_facts("m", 5, "challenger", registry)
    with pytest.raises(PromotionError, match="does not carry @challenger"):
        version_facts("m", 2, "challenger", registry)

    class Broken(FakeRegistry):
        def get_model_version(self, name: str, version: str) -> Any:
            raise FakeMlflowError("INTERNAL_ERROR")

    with pytest.raises(FakeMlflowError):
        version_facts("m", 2, "challenger", Broken({}, {}))


def test_open_for_harness_fault_version_without_training_tags(
    make_promoter: Callable[..., Promoter], fake_github: Any
) -> None:
    """A harness copy (D28) has no gate, lineage, month or MAE tags: no error, "not recorded"."""
    facts = VersionFacts(version=7, aliases=("challenger",), harness_fault="constant_output")
    result = make_promoter().open(facts)
    assert result["status"] == "opened"
    body = fake_github.pull(result["pr"])["body"]
    for item in (
        "Training run",
        "Validation month",
        "Validation MAE, challenger (version 7)",
        "Validation MAE, champion",
        "Validation MAE, baseline B0",
        "Gate verdict",
    ):
        assert f"| {item} | not recorded |" in body
    assert "\nharness fault: constant_output\n" in body
    assert parse_machine_line(body) == {"version": 7, "previous_version": 1}
    assert body.rstrip("\n").splitlines()[-1].startswith("mlops-promotion: ")
    assert "harness fault" not in fake_github.pull(make_promoter().open(FACTS)["pr"])["body"]


def test_reused_pull_request_gets_current_body_and_revert_restores_base(
    make_promoter: Callable[..., Promoter], fake_github: Any
) -> None:
    """M3-04: v5 opened while main serves v3, main moves to v4, open again, merge, revert."""
    from mlops_framework.promotion.values import replace_int

    def serve(version: int) -> None:
        text = fake_github.file_at("main", VALUES).decode()
        fake_github.push("main", VALUES, replace_int(text, "model.version", version).encode())

    serve(3)
    five = VersionFacts(version=5, aliases=("challenger",))
    first = make_promoter().open(five)
    assert parse_machine_line(fake_github.pull(first["pr"])["body"])["previous_version"] == 3
    serve(4)
    again = make_promoter().open(five)
    assert again["pr"] == first["pr"]
    assert (again["reused"], again["updated"], again["previous_version"]) == (True, True, 4)
    body = fake_github.pull(first["pr"])["body"]
    assert parse_machine_line(body) == {"version": 5, "previous_version": 4}
    assert "from 4 to 5" in body
    patches = [b for m, p, b in fake_github.requests if m == "PATCH"]
    assert len(patches) == 1
    fake_github.merge_by_person(first["pr"])
    assert values_version(fake_github) == 5
    fake_github.check_on_branch("revert/model-v5", "success")
    result = make_promoter().revert(first["pr"], timeout=120)
    assert result["restored_version"] == 4
    assert values_version(fake_github) == 4


def test_reused_pull_request_with_current_texts_is_not_patched(
    make_promoter: Callable[..., Promoter], fake_github: Any
) -> None:
    first = make_promoter().open(FACTS)
    again = make_promoter().open(FACTS)
    assert (again["pr"], again["reused"], again["updated"]) == (first["pr"], True, False)
    assert [b for m, p, b in fake_github.requests if m == "PATCH"] == []


def test_reused_pointer_pull_request_gets_current_body(
    make_promoter: Callable[..., Promoter], fake_github: Any
) -> None:
    pointer = b"outs:\n- md5: d7df\n  size: 1\n  hash: md5\n  path: x.parquet\n"
    fake_github.check_on_branch("data/pointer-2023-12", "failure")
    with pytest.raises(PromotionError, match="checks_failed"):
        make_promoter().publish_pointer("2023-12", pointer, md5="d7df")
    number = max(fake_github.pulls)
    fake_github.pulls[number]["body"] = "old text"
    fake_github.checks.clear()
    fake_github.check_on_branch("data/pointer-2023-12", "success")
    green(number)(fake_github)
    result = make_promoter().publish_pointer("2023-12", pointer, md5="d7df")
    assert (result["pr"], result["reused"], result["updated"]) == (number, True, True)
    assert parse_machine_line(fake_github.pull(number)["body"], POINTER_MARKER)["month"] == (
        "2023-12"
    )
