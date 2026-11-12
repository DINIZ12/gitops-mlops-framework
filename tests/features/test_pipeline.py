"""Monthly feature job and the ``mlops features`` CLI."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from mlops_framework.common.config import DataContract
from mlops_framework.common.storage import DataStore, month_key, raw_key
from mlops_framework.features import FEATURE_SET_VERSION, build_training_table
from mlops_framework.features.pipeline import (
    features_key,
    features_month,
    find_input_batch,
    meta_key,
)
from synth import make_raw_batch, write_raw_parquet

MONTH = "2024-03"


def _put_batch(store: DataStore, tmp_path: Path, stage: str, key: str, era: str = "2023") -> None:
    batch = make_raw_batch(MONTH, n=2000, seed=3, era=era, duplicate_share=0.001)
    local = write_raw_parquet(batch, tmp_path / f"{stage}.parquet", era)
    store.put_file(local, stage, key)


def test_features_month_from_raw_logs_a_warning(
    memory_store: DataStore,
    tmp_path: Path,
    contract: DataContract,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _put_batch(memory_store, tmp_path, "raw", raw_key(MONTH))
    with caplog.at_level(logging.WARNING):
        meta = features_month(MONTH, memory_store, contract=contract)
    assert "no validated batch" in caplog.text
    assert meta["source"] == f"raw/{raw_key(MONTH)}"

    written = memory_store.read_parquet("features", features_key(MONTH))
    expected = build_training_table(memory_store.read_parquet("raw", raw_key(MONTH)), MONTH)
    pd.testing.assert_frame_equal(written, expected.frame)

    stored_meta = memory_store.read_json("features", meta_key(MONTH))
    assert stored_meta == json.loads(json.dumps(meta, default=str))
    assert meta["rows_in"] == 2000
    assert meta["rows_out"] == expected.rows_out
    assert meta["drops"]["duplicates"] == 2
    assert meta["contract_version"] == contract.contract_version
    assert meta["feature_set_version"] == FEATURE_SET_VERSION
    assert meta["retained_after_duration_distance"] >= meta["rows_out"]
    assert meta["retained_share"] == pytest.approx(expected.rows_out / 2000)


def test_validated_batch_is_preferred(memory_store: DataStore, tmp_path: Path) -> None:
    _put_batch(memory_store, tmp_path, "raw", raw_key(MONTH))
    _put_batch(memory_store, tmp_path, "validated", month_key(MONTH, "batch.parquet"), "2026")
    assert find_input_batch(memory_store, MONTH) == (
        "validated",
        month_key(MONTH, "batch.parquet"),
    )
    _put_batch(memory_store, tmp_path, "validated", raw_key(MONTH))
    assert find_input_batch(memory_store, MONTH) == ("validated", raw_key(MONTH))


def test_ambiguous_or_missing_batch(memory_store: DataStore, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no validated or raw"):
        find_input_batch(memory_store, MONTH)
    _put_batch(memory_store, tmp_path, "validated", month_key(MONTH, "a.parquet"))
    _put_batch(memory_store, tmp_path, "validated", month_key(MONTH, "b.parquet"))
    with pytest.raises(FileNotFoundError, match="ambiguous"):
        find_input_batch(memory_store, MONTH)


def test_parquet_round_trip_keeps_the_dtype_contract(
    tmp_store: DataStore, tmp_path: Path, contract: DataContract
) -> None:
    _put_batch(tmp_store, tmp_path, "raw", raw_key(MONTH), era="2025")
    features_month(MONTH, tmp_store, contract=contract)
    written = tmp_store.read_parquet("features", features_key(MONTH))
    expected = build_training_table(tmp_store.read_parquet("raw", raw_key(MONTH)), MONTH).frame
    assert dict(written.dtypes) == dict(expected.dtypes)


def test_cli_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mlops_framework.cli import app

    root = tmp_path / "data"
    store = DataStore.local(root)
    for month in ("2024-02", "2024-03"):
        batch = make_raw_batch(month, n=500, seed=1)
        local = write_raw_parquet(batch, tmp_path / f"{month}.parquet", "2023")
        store.put_file(local, "raw", raw_key(month))
    monkeypatch.setenv("MLOPS_STORAGE_ROOT", str(root))
    runner = CliRunner()

    result = runner.invoke(app, ["features", "build", "--from", "2024-02", "--to", "2024-03"])
    assert result.exit_code == 0, result.output
    lines = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    assert [line["month"] for line in lines] == ["2024-02", "2024-03"]
    assert store.exists("features", features_key("2024-02"))

    single = runner.invoke(app, ["features", "build", "--month", "2024-03"])
    assert single.exit_code == 0, single.output

    for bad in (
        ["features", "build"],
        ["features", "build", "--month", "2024-03", "--from", "2024-01"],
        ["features", "build", "--from", "2024-03", "--to", "2024-01"],
    ):
        assert runner.invoke(app, bad).exit_code != 0, bad
