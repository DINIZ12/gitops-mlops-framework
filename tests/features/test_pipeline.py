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
    FeatureInputError,
    features_key,
    features_month,
    find_input_batch,
    meta_key,
)
from synth import make_raw_batch, run_data_path, small_batch_contract, write_raw_parquet

MONTH = "2024-03"


@pytest.fixture
def small_contract(contract: DataContract) -> DataContract:
    """The repository contract with ``min_rows`` low enough for 2,000-row batches."""
    return small_batch_contract(contract)


def _batch(era: str = "2023", **shares: float) -> pd.DataFrame:
    return make_raw_batch(MONTH, n=2000, seed=3, era=era, duplicate_share=0.001, **shares)


def _put_batch(store: DataStore, tmp_path: Path, stage: str, key: str, era: str = "2023") -> None:
    local = write_raw_parquet(_batch(era), tmp_path / f"{stage}.parquet", era)
    store.put_file(local, stage, key)


def test_features_month_from_the_validated_batch(
    memory_store: DataStore, tmp_path: Path, small_contract: DataContract
) -> None:
    result = run_data_path(
        memory_store, MONTH, _batch(), tmp_path, contract=small_contract, features=False
    )
    assert result["report"].status in {"pass", "warn"}
    meta = features_month(MONTH, memory_store, contract=small_contract)
    assert meta["source"] == f"validated/{raw_key(MONTH)}"

    written = memory_store.read_parquet("features", features_key(MONTH))
    expected = build_training_table(memory_store.read_parquet("validated", raw_key(MONTH)), MONTH)
    pd.testing.assert_frame_equal(written, expected.frame)
    # The canonical-typed validated batch gives the same table as the raw file.
    from_raw = build_training_table(memory_store.read_parquet("raw", raw_key(MONTH)), MONTH)
    pd.testing.assert_frame_equal(written, from_raw.frame)

    stored_meta = memory_store.read_json("features", meta_key(MONTH))
    assert stored_meta == json.loads(json.dumps(meta, default=str))
    assert meta["rows_in"] == 2000
    assert meta["rows_out"] == expected.rows_out
    assert meta["drops"]["duplicates"] == 2
    assert meta["contract_version"] == small_contract.contract_version
    assert meta["feature_set_version"] == FEATURE_SET_VERSION
    assert meta["retained_after_duration_distance"] >= meta["rows_out"]
    assert meta["retained_share"] == pytest.approx(expected.rows_out / 2000)
    assert meta["source_sha256"] == memory_store.sha256("raw", raw_key(MONTH))
    assert meta["source_sha256"] == result["report"].source_sha256
    assert meta["validation_status"] == result["report"].status


def test_features_refuse_a_validated_batch_of_another_raw_file(
    tmp_store: DataStore, tmp_path: Path, small_contract: DataContract
) -> None:
    run_data_path(tmp_store, MONTH, _batch(), tmp_path, contract=small_contract)
    # The month is re-published and ingested, but validation is not run again.
    run_data_path(
        tmp_store,
        MONTH,
        make_raw_batch(MONTH, n=2500, seed=8),
        tmp_path,
        contract=small_contract,
        validate=False,
    )
    with pytest.raises(FeatureInputError, match=r"another raw file.*run validation again"):
        features_month(MONTH, tmp_store, contract=small_contract)


def test_features_need_a_passing_validation_report(
    memory_store: DataStore, tmp_path: Path, small_contract: DataContract
) -> None:
    run_data_path(memory_store, MONTH, _batch(), tmp_path, contract=small_contract, features=False)
    report_key = month_key(MONTH, "validation_report.json")
    report = memory_store.read_json("validated", report_key)
    memory_store.write_json({**report, "status": "fail"}, "validated", report_key)
    with pytest.raises(FeatureInputError, match="status fail"):
        features_month(MONTH, memory_store, contract=small_contract)
    memory_store.delete("validated", report_key)
    with pytest.raises(FeatureInputError, match="no validation report"):
        features_month(MONTH, memory_store, contract=small_contract)
    assert not memory_store.exists("features", features_key(MONTH))


def test_validated_batch_keys(memory_store: DataStore, tmp_path: Path) -> None:
    _put_batch(memory_store, tmp_path, "validated", month_key(MONTH, "batch.parquet"), "2026")
    assert find_input_batch(memory_store, MONTH) == (
        "validated",
        month_key(MONTH, "batch.parquet"),
    )
    _put_batch(memory_store, tmp_path, "validated", raw_key(MONTH))
    assert find_input_batch(memory_store, MONTH) == ("validated", raw_key(MONTH))


def test_missing_validated_batch_never_falls_back_to_raw(
    memory_store: DataStore, tmp_path: Path, small_contract: DataContract
) -> None:
    with pytest.raises(FeatureInputError, match="validation must run first"):
        find_input_batch(memory_store, MONTH)
    _put_batch(memory_store, tmp_path, "raw", raw_key(MONTH))
    with pytest.raises(FeatureInputError, match="validation must run first"):
        features_month(MONTH, memory_store, contract=small_contract)
    assert not memory_store.exists("features", features_key(MONTH))


def test_ambiguous_validated_batch(memory_store: DataStore, tmp_path: Path) -> None:
    _put_batch(memory_store, tmp_path, "validated", month_key(MONTH, "a.parquet"))
    _put_batch(memory_store, tmp_path, "validated", month_key(MONTH, "b.parquet"))
    with pytest.raises(FileNotFoundError, match="ambiguous"):
        find_input_batch(memory_store, MONTH)


def test_quarantined_batch_gets_no_feature_table(
    memory_store: DataStore, tmp_path: Path, small_contract: DataContract
) -> None:
    rejected = _batch(non_positive_share=0.05)
    result = run_data_path(
        memory_store, MONTH, rejected, tmp_path, contract=small_contract, features=False
    )
    assert result["report"].status == "fail"
    assert result["report"].routed_to == "quarantine"
    with pytest.raises(FeatureInputError, match="rejected by the data contract"):
        features_month(MONTH, memory_store, contract=small_contract)
    assert not memory_store.exists("features", features_key(MONTH))


def test_quarantine_removes_an_earlier_feature_table(
    tmp_store: DataStore,
    tmp_path: Path,
    small_contract: DataContract,
    caplog: pytest.LogCaptureFixture,
) -> None:
    good = run_data_path(tmp_store, MONTH, _batch(), tmp_path, contract=small_contract)
    assert good["features_meta"] is not None
    assert tmp_store.exists("features", features_key(MONTH))

    # The month is re-published with a batch that fails the contract.
    with caplog.at_level(logging.WARNING):
        bad = run_data_path(
            tmp_store, MONTH, _batch(non_positive_share=0.05), tmp_path, contract=small_contract
        )
    assert bad["report"].status == "fail"
    assert not tmp_store.exists("features", features_key(MONTH))
    assert not tmp_store.exists("features", meta_key(MONTH))
    assert "removed its earlier feature table" in caplog.text


def test_parquet_round_trip_keeps_the_dtype_contract(
    tmp_store: DataStore, tmp_path: Path, small_contract: DataContract
) -> None:
    run_data_path(tmp_store, MONTH, _batch("2025"), tmp_path, contract=small_contract, era="2025")
    written = tmp_store.read_parquet("features", features_key(MONTH))
    expected = build_training_table(tmp_store.read_parquet("raw", raw_key(MONTH)), MONTH).frame
    assert dict(written.dtypes) == dict(expected.dtypes)


def test_cli_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, small_contract: DataContract
) -> None:
    from mlops_framework.cli import app

    root = tmp_path / "data"
    store = DataStore.local(root)
    for month in ("2024-02", "2024-03"):
        batch = make_raw_batch(month, n=500, seed=1)
        run_data_path(
            store, month, batch, tmp_path / month, contract=small_contract, features=False
        )
    monkeypatch.setenv("MLOPS_STORAGE_ROOT", str(root))
    runner = CliRunner()

    result = runner.invoke(app, ["features", "build", "--from", "2024-02", "--to", "2024-03"])
    assert result.exit_code == 0, result.output
    lines = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    assert [line["month"] for line in lines] == ["2024-02", "2024-03"]
    assert store.exists("features", features_key("2024-02"))

    single = runner.invoke(app, ["features", "build", "--month", "2024-03"])
    assert single.exit_code == 0, single.output

    not_validated = runner.invoke(app, ["features", "build", "--month", "2024-04"])
    assert not_validated.exit_code == 1  # clean error line, see tests/common/test_cli_errors.py
    assert not_validated.stdout == ""
    assert "error: " in not_validated.stderr

    for bad in (
        ["features", "build"],
        ["features", "build", "--month", "2024-03", "--from", "2024-01"],
        ["features", "build", "--from", "2024-03", "--to", "2024-01"],
    ):
        assert runner.invoke(app, bad).exit_code != 0, bad
