from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mlops_framework.cli import app
from mlops_framework.common.storage import DataStore

runner = CliRunner()


@pytest.fixture
def store_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "store"
    monkeypatch.setenv("MLOPS_STORAGE_ROOT", str(root))
    return root


def invoke(*args: str):
    return runner.invoke(app, ["ingestion", *args])


def test_ingest_range_then_rerun_is_unchanged(mirror: Path, store_root: Path) -> None:
    args = ["ingest", "--from", "2024-01", "--to", "2024-02", "--source", str(mirror), "--json"]
    first = invoke(*args)
    assert first.exit_code == 0, first.output
    data = json.loads(first.stdout)
    assert [(m["month"], m["status"], m["rows"]) for m in data["months"]] == [
        ("2024-01", "new", 300),
        ("2024-02", "new", 400),
    ]
    assert data["dvc"] == {"skipped": "store is not a local directory inside a DVC repository"}
    assert (store_root / "raw/green/2024-02/green_tripdata_2024-02.parquet").is_file()

    second = json.loads(invoke(*args).stdout)
    assert [m["status"] for m in second["months"]] == ["unchanged", "unchanged"]


def test_ingest_missing_month_exits_1(mirror: Path, store_root: Path) -> None:
    result = invoke("ingest", "--month", "2024-03", "--source", str(mirror), "--no-dvc")
    assert result.exit_code == 1
    assert "2024-03: missing" in result.output


def test_ingest_needs_month_or_range(mirror: Path, store_root: Path) -> None:
    assert invoke("ingest", "--source", str(mirror)).exit_code != 0
    both = invoke("ingest", "--month", "2024-01", "--from", "2024-01", "--source", str(mirror))
    assert both.exit_code != 0


def test_check_month_and_pending(mirror: Path, store_root: Path) -> None:
    one = json.loads(
        invoke("check", "--month", "2024-02", "--source", str(mirror), "--json").stdout
    )
    assert one["available"] is True
    assert one["ingested"] is False
    assert one["size"] > 0

    invoke("ingest", "--month", "2024-01", "--source", str(mirror), "--no-dvc")
    summary = invoke("check", "--from", "2023-12", "--source", str(mirror), "--json")
    assert summary.exit_code == 0, summary.output
    data = json.loads(summary.stdout)
    assert data["newest_ingested"] == "2024-01"
    assert data["newest_available"] == "2024-02"
    assert data["pending"] == ["2024-02"]


def test_list(mirror: Path, store_root: Path) -> None:
    invoke("ingest", "--from", "2024-01", "--to", "2024-02", "--source", str(mirror), "--no-dvc")
    rows = json.loads(invoke("list", "--json").stdout)
    assert [(r["month"], r["rows"], r["history"]) for r in rows] == [
        ("2024-01", 300, 0),
        ("2024-02", 400, 0),
    ]
    text = invoke("list")
    assert "2 month(s)" in text.output


def test_ingest_records_dvc_md5_and_skips_tracked_months(
    mirror: Path, store_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mlops_framework.ingestion import dvc
    from mlops_framework.ingestion.ingest import read_meta

    calls: list[list[Path]] = []

    def fake_track(paths, repo_root, *, push=True):
        calls.append(list(paths))
        return dvc.DvcOutcome(md5={str(p): f"md5-{p.name}" for p in paths}, push_skipped="test")

    monkeypatch.setattr(dvc, "find_dvc_root", lambda path: store_root)
    monkeypatch.setattr(dvc, "track_files", fake_track)
    args = ["ingest", "--from", "2024-01", "--to", "2024-02", "--source", str(mirror), "--json"]

    first = invoke(*args)
    assert first.exit_code == 0, first.output
    assert [p.name for p in calls[0]] == [
        "green_tripdata_2024-01.parquet",
        "green_tripdata_2024-02.parquet",
    ]
    data = json.loads(first.stdout)
    assert data["dvc"]["added"] == 2
    assert data["months"][0]["dvc_md5"] == "md5-green_tripdata_2024-01.parquet"
    store = DataStore.local(store_root)
    assert read_meta(store, "2024-02").current.dvc_md5 == "md5-green_tripdata_2024-02.parquet"

    second = invoke(*args)
    assert second.exit_code == 0, second.output
    assert calls[1] == []  # unchanged months that DVC already tracks are not re-added


def test_dvc_error_makes_ingest_exit_1_but_keeps_files(
    mirror: Path, store_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mlops_framework.ingestion import dvc

    monkeypatch.setattr(dvc, "find_dvc_root", lambda path: store_root)
    monkeypatch.setattr(
        dvc, "track_files", lambda paths, repo, *, push=True: dvc.DvcOutcome(error="dvc add failed")
    )
    result = invoke("ingest", "--month", "2024-01", "--source", str(mirror))
    assert result.exit_code == 1
    assert "dvc add failed" in result.stdout
    assert (store_root / "raw/green/2024-01/green_tripdata_2024-01.parquet").is_file()
