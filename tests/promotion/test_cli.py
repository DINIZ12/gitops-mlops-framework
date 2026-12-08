"""``mlops promotion ...`` and ``mlops ingestion publish-pointer`` end to end against fakes.

The whole chain runs: App settings from the environment, JWT signed with the test key, token
exchange, REST calls on the fake GitHub API. The last test checks that no key material, JWT
or installation token reaches a log line, an error text or a result document.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from mlops_framework.cli import app
from mlops_framework.common.storage import DataStore
from mlops_framework.promotion import cli as promotion_cli
from mlops_framework.promotion.service import PromotionError, VersionFacts

runner = CliRunner()
FACTS = VersionFacts(
    version=3,
    run_id="run3",
    validation_month="2024-02",
    challenger_mae="2.5",
    champion_mae="2.7",
    champion_version="1",
    baseline_mae="3.1",
    gate_verdict="pass",
    aliases=("challenger",),
)
POINTER = (
    b"outs:\n- md5: 0123456789abcdef0123456789abcdef\n  size: 2048\n  hash: md5\n"
    b"  path: green_tripdata_2024-02.parquet\n"
)
POINTER_PATH = "data/raw/green/2024-02/green_tripdata_2024-02.parquet.dvc"


@pytest.fixture
def facts(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_facts(settings: Any, version: int) -> VersionFacts:
        if version != 3:
            raise PromotionError(f"model nyc-green-duration has no version {version}")
        return FACTS

    monkeypatch.setattr(promotion_cli, "_version_facts", fake_facts)


def invoke(*args: str) -> tuple[int, dict[str, Any], str]:
    result = runner.invoke(app, list(args))
    return result.exit_code, json.loads(result.stdout), result.output


def test_open_wait_merge_and_revert(github_env: Any, facts: None) -> None:
    code, opened, _ = invoke("promotion", "open", "--version", "3")
    assert code == 0
    assert opened["status"] == "opened"
    assert opened["branch"] == "promote/model-v3"
    pr = opened["pr"]
    github_env.check_on_branch("promote/model-v3", "success")
    code, merged, _ = invoke("promotion", "wait-merge", "--pr", str(pr))
    assert code == 0
    assert merged["merged"] is True
    assert merged["mode"] == "auto"
    code, again, _ = invoke("promotion", "open", "--version", "3")
    assert code == 0
    assert again["status"] == "already_deployed"
    github_env.check_on_branch("revert/model-v3", "success")
    code, reverted, _ = invoke("promotion", "revert", "--pr", str(pr), "--timeout", "120")
    assert code == 0
    assert reverted["status"] == "reverted"
    assert reverted["restored_version"] == 1
    code, not_needed, _ = invoke("promotion", "revert", "--pr", str(pr))
    assert code == 0
    assert not_needed["status"] == "not_needed"


def test_wait_merge_outcomes_and_exit_codes(github_env: Any, facts: None) -> None:
    _, opened, _ = invoke("promotion", "open", "--version", "3")
    pr = str(opened["pr"])
    code, doc, _ = invoke(
        "promotion", "wait-merge", "--pr", pr, "--mode", "manual", "--timeout", "40"
    )
    assert code == 1
    assert doc["reason"] == "timeout"
    assert doc["merged"] is False
    assert "neither merged nor closed" in doc["error"]
    github_env.check_on_branch("promote/model-v3", "failure")
    code, doc, _ = invoke("promotion", "wait-merge", "--pr", pr, "--mode", "auto")
    assert code == 0
    assert doc["merged"] is False
    assert doc["reason"] == "checks_failed"
    github_env.close_pull(int(pr))
    code, doc, _ = invoke("promotion", "wait-merge", "--pr", pr)
    assert code == 0
    assert doc["reason"] == "closed"
    result = runner.invoke(app, ["promotion", "wait-merge", "--pr", pr, "--mode", "fast"])
    assert result.exit_code == 2


def test_open_refuses_a_version_without_challenger(github_env: Any, facts: None) -> None:
    code, doc, output = invoke("promotion", "open", "--version", "9")
    assert code == 1
    assert doc["status"] == "error"
    assert "no version 9" in doc["error"]
    assert "error: model nyc-green-duration has no version 9" in output
    assert not [r for r in github_env.requests if r[0] != "GET"]


def test_missing_app_settings_is_an_error(monkeypatch: pytest.MonkeyPatch, facts: None) -> None:
    code, doc, _ = invoke("promotion", "open", "--version", "3")
    assert code == 1
    assert "MLOPS_GITHUB_APP_CLIENT_ID is not set" in doc["error"]


@pytest.fixture
def raw_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DataStore:
    store = DataStore.local(tmp_path / "data")
    monkeypatch.setenv("MLOPS_STORAGE_ROOT", str(tmp_path / "data"))
    return store


def test_publish_pointer_new_then_unchanged(github_env: Any, raw_store: DataStore) -> None:
    raw_store.write_bytes("raw", "green/2024-02/green_tripdata_2024-02.parquet.dvc", POINTER)
    github_env.check_on_branch("data/pointer-2024-02", "success")
    code, doc, _ = invoke("ingestion", "publish-pointer", "--month", "2024-02")
    assert code == 0
    assert doc["status"] == "merged"
    assert doc["change"] == "new"
    assert doc["md5"] == "0123456789abcdef0123456789abcdef"
    assert github_env.file_at("main", POINTER_PATH) == POINTER
    assert "2048 bytes" in github_env.pull(doc["pr"])["body"]
    code, doc, _ = invoke("ingestion", "publish-pointer", "--month", "2024-02")
    assert code == 0
    assert doc["status"] == "unchanged"


def test_publish_pointer_changed_failed_check_and_missing(
    github_env: Any, raw_store: DataStore
) -> None:
    github_env.push("main", POINTER_PATH, POINTER.replace(b"0123", b"ffff"))
    raw_store.write_bytes("raw", "green/2024-02/green_tripdata_2024-02.parquet.dvc", POINTER)
    github_env.check_on_branch("data/pointer-2024-02", "failure")
    code, doc, _ = invoke("ingestion", "publish-pointer", "--month", "2024-02")
    assert code == 1
    assert doc["reason"] == "checks_failed"
    assert doc["status"] == "failed"
    code, doc, _ = invoke("ingestion", "publish-pointer", "--month", "2024-03")
    assert code == 1
    assert "no DVC pointer for 2024-03" in doc["error"]
    raw_store.write_bytes("raw", "green/2024-04/green_tripdata_2024-04.parquet.dvc", b"outs: []\n")
    code, doc, _ = invoke("ingestion", "publish-pointer", "--month", "2024-04")
    assert code == 1
    assert "no output md5" in doc["error"]


def _secrets(github_env: Any, app_key: Any) -> list[str]:
    body_lines = [
        line for line in app_key.pem.decode().splitlines() if line and "PRIVATE KEY" not in line
    ]
    bearer = {
        h["Authorization"].removeprefix("Bearer ")
        for h in github_env.headers_seen
        if "Authorization" in h
    }
    assert any(b.startswith("ghs_") for b in bearer)  # installation tokens were used
    assert any(b.count(".") == 2 for b in bearer)  # and App JWTs
    return [*body_lines, *bearer]


def test_no_key_material_in_logs_errors_or_documents(
    github_env: Any,
    app_key: Any,
    facts: None,
    raw_store: DataStore,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    caplog.set_level(logging.DEBUG)
    outputs: list[str] = []

    def run(*args: str) -> None:
        result = runner.invoke(app, ["--log-level", "DEBUG", *args])
        outputs.append(result.output)
        if result.exception and not isinstance(result.exception, SystemExit):
            outputs.append(repr(result.exception))

    run("promotion", "open", "--version", "3")
    pr = max(github_env.pulls)
    github_env.check_on_branch("promote/model-v3", "success")
    run("promotion", "wait-merge", "--pr", str(pr))
    github_env.check_on_branch("revert/model-v3", "failure")
    run("promotion", "revert", "--pr", str(pr), "--timeout", "30")
    raw_store.write_bytes("raw", "green/2024-02/green_tripdata_2024-02.parquet.dvc", POINTER)
    run("ingestion", "publish-pointer", "--month", "2024-02", "--timeout", "20")
    run("promotion", "wait-merge", "--pr", "999")  # GitHub answers 404
    assert "HTTP 404" in outputs[-1]
    # a key file that does not hold a usable key: the error names the file, not its content
    bad = tmp_path / "bad.pem"
    bad.write_bytes(app_key.pem.replace(b"MII", b"XXX"))
    monkeypatch.setenv("MLOPS_GITHUB_APP_PRIVATE_KEY_FILE", str(bad))
    run("promotion", "wait-merge", "--pr", str(pr))
    assert "cannot sign an RS256 JWT" in outputs[-1]

    # the DEBUG logs of the commands are part of the captured output
    assert any("installation token obtained" in o for o in outputs)
    assert any("committed deploy/kind/model-api-values.yaml" in o for o in outputs)
    secrets = _secrets(github_env, app_key)
    corrupted = [line for line in bad.read_text().splitlines() if "PRIVATE KEY" not in line]
    texts = [
        caplog.text,
        *outputs,
        *(p["body"] + p["title"] for p in github_env.pulls.values()),
        *github_env.messages.values(),
    ]
    for text in texts:
        for secret in [*secrets, *corrupted]:
            assert secret not in text


# --------------------------------------------------------------------------- finalize, metrics
def merged_promotion(github_env: Any, *, by_person: bool = False) -> int:
    _, opened, _ = invoke("promotion", "open", "--version", "3")
    pr = int(opened["pr"])
    if by_person:
        github_env.merge_by_person(pr, "DINIZ12")
    else:
        github_env.check_on_branch("promote/model-v3", "success")
        code, merged, _ = invoke("promotion", "wait-merge", "--pr", str(pr))
        assert code == 0
        assert merged["merged"] is True
        assert merged["version"] == 3
        assert merged["merged_at"]
    return pr


def test_finalize_promotes_with_merger_as_approver(
    github_env: Any, facts: None, registry_calls: Any, pushgateway: Any
) -> None:
    pr = merged_promotion(github_env, by_person=True)
    code, doc, _ = invoke("promotion", "finalize", "--version", "3", "--pr", str(pr))
    assert code == 0, doc
    assert registry_calls.promoted == [(3, "DINIZ12", pr)]
    assert doc["status"] == "promoted"
    assert doc["pr"] == pr
    assert doc["merged_by"] == "DINIZ12"
    assert doc["merge_sha"] == github_env.branches["main"]
    assert doc["reference_key"] == "nyc-green-duration/v3/reference.parquet"
    assert doc["pushgateway"]["pushed"] is True
    assert "warnings" not in doc
    assert pushgateway.pushes == [("http://pushgateway.test:9091", "mlops_promotion")]
    assert pushgateway.value("mlops_promotion_last_result", result="promoted") == 1.0
    assert pushgateway.value("mlops_promotion_last_result", result="reverted") == 0.0
    assert pushgateway.value("mlops_promotion_last_result", result="not_merged") == 0.0
    assert pushgateway.value("mlops_promotion_last_version") == 3.0
    assert pushgateway.value("mlops_promotion_last_run_timestamp_seconds") is not None
    assert pushgateway.value("mlops_promotion_last_failure_timestamp_seconds") is None


def test_finalize_refuses_unmerged_pull_request(
    github_env: Any, facts: None, registry_calls: Any, pushgateway: Any
) -> None:
    _, opened, _ = invoke("promotion", "open", "--version", "3")
    code, doc, output = invoke("promotion", "finalize", "--version", "3", "--pr", str(opened["pr"]))
    assert code == 1
    assert "is not merged" in doc["error"]
    assert "is not merged" in output
    assert registry_calls.promoted == []
    assert pushgateway.pushes == []


def test_finalize_refuses_pull_request_for_other_version(
    github_env: Any, facts: None, registry_calls: Any
) -> None:
    pr = merged_promotion(github_env)
    code, doc, _ = invoke("promotion", "finalize", "--version", "4", "--pr", str(pr))
    assert code == 1
    assert f"pull request #{pr} promotes version 3, not version 4" in doc["error"]
    assert registry_calls.promoted == []
    code, doc, _ = invoke("promotion", "finalize", "--version", "3", "--pr", "999")
    assert code == 1  # no such pull request
    assert registry_calls.promoted == []


def test_finalize_registry_failure_is_an_error(
    github_env: Any, facts: None, registry_calls: Any
) -> None:
    pr = merged_promotion(github_env)
    registry_calls.error = FileNotFoundError("no feature table for 2023-11")
    code, doc, _ = invoke("promotion", "finalize", "--version", "3", "--pr", str(pr))
    assert code == 1
    assert "2023-11" in doc["error"]


def test_revert_sets_release_tags_and_pushes_failure(
    github_env: Any, facts: None, registry_calls: Any, pushgateway: Any
) -> None:
    pr = merged_promotion(github_env)
    code, _, _ = invoke("promotion", "finalize", "--version", "3", "--pr", str(pr))
    assert code == 0
    github_env.check_on_branch("revert/model-v3", "success")
    code, doc, _ = invoke("promotion", "revert", "--pr", str(pr), "--timeout", "120")
    assert code == 0, doc
    assert doc["status"] == "reverted"
    assert registry_calls.reverted == [(3, doc["pr"])]
    assert doc["tags_written"]["release_result"] == "reverted"
    assert doc["tags_written"]["revert_pr"] == str(doc["pr"])
    assert pushgateway.value("mlops_promotion_last_result", result="reverted") == 1.0
    assert pushgateway.value("mlops_promotion_last_result", result="promoted") == 0.0
    failure = pushgateway.value("mlops_promotion_last_failure_timestamp_seconds")
    assert failure is not None
    # a later success replaces the result series but keeps the time of the last failure
    code, _, _ = invoke("promotion", "finalize", "--version", "3", "--pr", str(pr))
    assert code == 0
    assert pushgateway.value("mlops_promotion_last_result", result="promoted") == 1.0
    assert pushgateway.value("mlops_promotion_last_failure_timestamp_seconds") == failure
    # nothing to revert: no tags, no push
    pushes = len(pushgateway.pushes)
    code, doc, _ = invoke("promotion", "revert", "--pr", str(pr))
    assert doc["status"] == "not_needed"
    assert len(registry_calls.reverted) == 1
    assert len(pushgateway.pushes) == pushes


def test_revert_tag_failure_after_merge_is_reported(
    github_env: Any, facts: None, registry_calls: Any
) -> None:
    pr = merged_promotion(github_env)
    github_env.check_on_branch("revert/model-v3", "success")
    registry_calls.error = RuntimeError("registry is down")
    code, doc, _ = invoke("promotion", "revert", "--pr", str(pr), "--timeout", "120")
    assert code == 1
    assert doc["status"] == "reverted"  # the revert itself is merged
    assert "is merged, but the release tags could not be written" in doc["error"]
    assert "registry is down" in doc["error"]


def test_wait_merge_not_merged_pushes_failure(
    github_env: Any, facts: None, pushgateway: Any
) -> None:
    _, opened, _ = invoke("promotion", "open", "--version", "3")
    github_env.close_pull(opened["pr"])
    code, doc, _ = invoke("promotion", "wait-merge", "--pr", str(opened["pr"]))
    assert code == 0
    assert doc["merged"] is False
    assert pushgateway.value("mlops_promotion_last_result", result="not_merged") == 1.0
    assert pushgateway.value("mlops_promotion_last_version") == 3.0
    assert pushgateway.value("mlops_promotion_last_failure_timestamp_seconds") is not None


def test_failed_metric_push_is_a_warning(
    github_env: Any, facts: None, registry_calls: Any, pushgateway: Any
) -> None:
    pushgateway.fail = True
    pr = merged_promotion(github_env)
    code, doc, _ = invoke("promotion", "finalize", "--version", "3", "--pr", str(pr))
    assert code == 0
    assert registry_calls.promoted == [(3, github_env.bot, pr)]
    assert doc["pushgateway"]["pushed"] is False
    assert "connection refused" in doc["pushgateway"]["reason"]
    assert doc["warnings"] == [
        "Pushgateway push of mlops_promotion failed: OSError: connection refused"
    ]


def test_no_push_without_pushgateway(github_env: Any, facts: None, registry_calls: Any) -> None:
    pr = merged_promotion(github_env)
    code, doc, _ = invoke("promotion", "finalize", "--version", "3", "--pr", str(pr))
    assert code == 0
    assert doc["pushgateway"] == {
        "pushed": False,
        "job": "mlops_promotion",
        "reason": "no Pushgateway URL configured",
    }
    assert "warnings" not in doc


def test_open_check_deployed_first(github_env: Any, facts: None) -> None:
    # version 1 is what the values file serves; it has no @challenger (fake facts refuse it)
    code, refused, _ = invoke("promotion", "open", "--version", "1")
    assert code == 1
    assert "no version 1" in refused["error"]
    code, deployed, _ = invoke("promotion", "open", "--version", "1", "--check-deployed-first")
    assert code == 0
    assert deployed["status"] == "already_deployed"
    assert deployed["version"] == deployed["previous_version"] == 1
    assert deployed["checked_before_registry"] is True
    # another version: the registry is read as before, and the pull request is opened
    code, opened, _ = invoke("promotion", "open", "--version", "3", "--check-deployed-first")
    assert code == 0
    assert opened["status"] == "opened"
