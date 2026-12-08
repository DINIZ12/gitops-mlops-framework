"""``mlops validation run``."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from mlops_framework.cli import app
from mlops_framework.common.storage import DataStore
from mlops_framework.validation import read_report
from synth import make_raw_batch


@pytest.fixture
def cli_store(tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch) -> DataStore:
    """Configs with ``min_rows: 1000`` and a local store, both selected via the environment."""
    configs = tmp_path / "configs"
    shutil.copytree(config_dir, configs)
    contract_path = configs / "data_contract.yaml"
    data = yaml.safe_load(contract_path.read_text(encoding="utf-8"))
    data["min_rows"] = 1000
    contract_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    root = tmp_path / "data"
    monkeypatch.setenv("MLOPS_CONFIG_DIR", str(configs))
    monkeypatch.setenv("MLOPS_STORAGE_ROOT", str(root))
    monkeypatch.setenv("MLOPS_STORAGE_KIND", "local")
    return DataStore.local(root)


def test_validation_is_registered() -> None:
    result = CliRunner().invoke(app, ["validation", "--help"])
    assert result.exit_code == 0
    assert "run" in result.output


def test_run_single_month_passes(cli_store: DataStore, put_raw: Callable[..., str]) -> None:
    put_raw(cli_store, "2024-03", make_raw_batch("2024-03", n=5000, seed=41))
    result = CliRunner().invoke(app, ["validation", "run", "--month", "2024-03"])

    assert result.exit_code == 0, result.output
    assert "2024-03  pass" in result.stdout
    assert read_report("2024-03", cli_store).routed_to == "validated"


def test_run_range_exits_non_zero_when_a_batch_fails(
    cli_store: DataStore, put_raw: Callable[..., str]
) -> None:
    put_raw(cli_store, "2024-03", make_raw_batch("2024-03", n=5000, seed=42))
    put_raw(cli_store, "2024-04", make_raw_batch("2024-04", n=5000, seed=43, null_share=0.3))
    put_raw(
        cli_store,
        "2024-05",
        make_raw_batch("2024-05", n=5000, seed=44, era="2025"),
        era="2025",
    )
    result = CliRunner().invoke(app, ["validation", "run", "--from", "2024-03", "--to", "2024-05"])

    assert result.exit_code == 1
    lines = result.stdout.splitlines()
    assert lines[0].startswith("month")
    assert lines[1].startswith("2024-03  pass")
    assert lines[2].startswith("2024-04  fail")
    assert "FAIL joint_missing" in lines[2]
    assert lines[3].startswith("2024-05  warn")
    assert "warn new_optional_columns" in lines[3]
    assert read_report("2024-04", cli_store).routed_to == "quarantine"


def test_missing_raw_month_is_an_error(cli_store: DataStore) -> None:
    result = CliRunner().invoke(app, ["validation", "run", "--month", "2024-03"])
    assert result.exit_code == 1
    assert "2024-03  error" in result.stdout


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--from", "2024-01"],
        ["--month", "2024-01", "--from", "2024-01", "--to", "2024-02"],
        ["--from", "2024-03", "--to", "2024-01"],  # empty range: nothing would be validated
    ],
)
def test_bad_arguments(cli_store: DataStore, args: list[str]) -> None:
    result = CliRunner().invoke(app, ["validation", "run", *args])
    assert result.exit_code == 2


def test_json_document_and_exit_zero_on_fail(
    cli_store: DataStore, put_raw: Callable[..., str]
) -> None:
    import json

    put_raw(cli_store, "2024-04", make_raw_batch("2024-04", n=5000, seed=43, null_share=0.3))
    plain = CliRunner().invoke(app, ["validation", "run", "--month", "2024-04", "--json"])
    assert plain.exit_code == 1  # default unchanged: a failed batch exits 1
    result = CliRunner().invoke(
        app, ["validation", "run", "--month", "2024-04", "--json", "--exit-zero-on-fail"]
    )
    assert result.exit_code == 0, result.output
    doc = json.loads(result.stdout)
    assert doc["contract_failed"] is True
    assert doc["error"] is False
    (month,) = doc["months"]
    assert month["month"] == "2024-04"
    assert month["status"] == "fail"
    assert month["routed_to"] == "quarantine"
    assert "joint_missing" in month["failures"]
    reason = next(r for r in month["reasons"] if r["check"] == "joint_missing")
    assert reason["share"] > reason["fail_limit"]
    assert json.loads(plain.stdout)["months"][0]["routed_to"] == "quarantine"


def test_json_pass_and_missing_month(cli_store: DataStore, put_raw: Callable[..., str]) -> None:
    import json

    put_raw(cli_store, "2024-03", make_raw_batch("2024-03", n=5000, seed=41))
    ok = CliRunner().invoke(app, ["validation", "run", "--month", "2024-03", "--json"])
    assert ok.exit_code == 0, ok.output
    doc = json.loads(ok.stdout)
    assert doc["contract_failed"] is False
    assert doc["months"][0]["routed_to"] == "validated"
    assert doc["months"][0]["reasons"] == []

    missing = CliRunner().invoke(
        app, ["validation", "run", "--month", "2024-06", "--json", "--exit-zero-on-fail"]
    )
    assert missing.exit_code == 1  # a missing raw batch is an error even with the option
    assert json.loads(missing.stdout)["months"][0]["status"] == "error"
