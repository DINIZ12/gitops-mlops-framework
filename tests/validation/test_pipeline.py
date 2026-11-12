"""validate_month: reports, routing to validated/quarantine, idempotency."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

import pandas as pd
import pytest

from mlops_framework.common.config import DataContract
from mlops_framework.common.schema import COLUMN_KINDS, canonical_dtype
from mlops_framework.common.storage import DataStore, raw_key
from mlops_framework.validation import (
    ValidationReport,
    batch_key,
    read_report,
    report_key,
    validate_month,
)
from synth import make_raw_batch

MONTH = "2024-03"
NOW = datetime(2026, 11, 1, 9, 30, tzinfo=UTC)


def test_passing_batch_goes_to_validated(
    tmp_store: DataStore, put_raw: Callable[..., str], small_contract: DataContract
) -> None:
    raw = make_raw_batch(MONTH, n=5000, seed=31)
    put_raw(tmp_store, MONTH, raw)
    report = validate_month(MONTH, tmp_store, small_contract, now=NOW)

    assert report.status == "pass"
    assert report.routed_to == "validated"
    assert report.source_key == raw_key(MONTH)
    assert report.source_sha256 == tmp_store.sha256("raw", raw_key(MONTH))
    assert tmp_store.list_keys("validated") == sorted([batch_key(MONTH), report_key(MONTH)])
    assert tmp_store.list_keys("quarantine") == []

    validated = tmp_store.read_parquet("validated", batch_key(MONTH))
    assert len(validated) == len(raw)
    for column in small_contract.columns.required:
        assert str(validated[column].dtype) == str(canonical_dtype(COLUMN_KINDS[column]))
    assert (
        ValidationReport.model_validate(tmp_store.read_json("validated", report_key(MONTH)))
        == report
    )


def test_warning_batch_goes_to_validated(
    tmp_store: DataStore, put_raw: Callable[..., str], small_contract: DataContract
) -> None:
    raw = make_raw_batch("2026-08", n=5000, seed=32, era="2026", null_share=0.15)
    put_raw(tmp_store, "2026-08", raw, era="2026")
    report = validate_month("2026-08", tmp_store, small_contract, now=NOW)

    assert report.status == "warn"
    assert report.routed_to == "validated"
    validated = tmp_store.read_parquet("validated", batch_key("2026-08"))
    assert len(validated) == 5000
    assert {"cbd_congestion_fee", "request_source"} <= set(validated.columns)


@pytest.mark.parametrize(
    "corrupt",
    [
        pytest.param(lambda df: df.drop(columns=["PULocationID"]), id="missing-column"),
        pytest.param(
            lambda df: df.assign(trip_distance=df["trip_distance"].astype("str")), id="wrong-type"
        ),
    ],
)
def test_failing_batch_is_quarantined_untouched(
    tmp_store: DataStore,
    tmp_path,
    small_contract: DataContract,
    corrupt: Callable[[pd.DataFrame], pd.DataFrame],
) -> None:
    local = tmp_path / "bad.parquet"
    corrupt(make_raw_batch(MONTH, n=5000, seed=33)).to_parquet(local)
    tmp_store.put_file(local, "raw", raw_key(MONTH))
    report = validate_month(MONTH, tmp_store, small_contract, now=NOW)

    assert report.status == "fail"
    assert report.routed_to == "quarantine"
    assert tmp_store.list_keys("validated") == []
    assert tmp_store.list_keys("quarantine") == sorted([batch_key(MONTH), report_key(MONTH)])
    assert tmp_store.read_bytes("quarantine", batch_key(MONTH)) == local.read_bytes()
    stored = ValidationReport.model_validate(tmp_store.read_json("quarantine", report_key(MONTH)))
    assert stored.failures == report.failures


def test_share_failure_is_quarantined(
    memory_store: DataStore, put_raw: Callable[..., str], small_contract: DataContract
) -> None:
    put_raw(memory_store, MONTH, make_raw_batch(MONTH, n=5000, seed=34, null_share=0.30))
    report = validate_month(MONTH, memory_store, small_contract, now=NOW)
    assert report.failures == ["joint_missing", "trip_type_missing"]
    assert memory_store.list_keys("validated") == []
    assert memory_store.sha256("quarantine", batch_key(MONTH)) == report.source_sha256


def test_rerun_is_idempotent(
    tmp_store: DataStore, put_raw: Callable[..., str], small_contract: DataContract
) -> None:
    put_raw(tmp_store, MONTH, make_raw_batch(MONTH, n=5000, seed=35))
    first = validate_month(MONTH, tmp_store, small_contract, now=NOW)
    keys = {s: tmp_store.list_keys(s) for s in ("validated", "quarantine")}
    batch_hash = tmp_store.sha256("validated", batch_key(MONTH))
    report_bytes = tmp_store.read_bytes("validated", report_key(MONTH))

    second = validate_month(MONTH, tmp_store, small_contract, now=NOW)
    assert second == first
    assert {s: tmp_store.list_keys(s) for s in ("validated", "quarantine")} == keys
    assert tmp_store.sha256("validated", batch_key(MONTH)) == batch_hash
    assert tmp_store.read_bytes("validated", report_key(MONTH)) == report_bytes


def test_rerun_with_other_outcome_moves_the_batch(
    tmp_store: DataStore,
    put_raw: Callable[..., str],
    small_contract: DataContract,
    contract: DataContract,
) -> None:
    put_raw(tmp_store, MONTH, make_raw_batch(MONTH, n=5000, seed=36))
    assert validate_month(MONTH, tmp_store, contract, now=NOW).status == "fail"  # < 20,000 rows
    assert tmp_store.list_keys("validated") == []

    assert validate_month(MONTH, tmp_store, small_contract, now=NOW).status == "pass"
    assert tmp_store.list_keys("quarantine") == []
    assert read_report(MONTH, tmp_store).routed_to == "validated"

    assert validate_month(MONTH, tmp_store, contract, now=NOW).status == "fail"
    assert tmp_store.list_keys("validated") == []
    assert read_report(MONTH, tmp_store).routed_to == "quarantine"


def test_unreadable_raw_file_is_quarantined(
    tmp_store: DataStore, small_contract: DataContract
) -> None:
    tmp_store.write_bytes("raw", raw_key(MONTH), b"this is not parquet")
    report = validate_month(MONTH, tmp_store, small_contract, now=NOW)

    assert report.status == "fail"
    assert report.failures == ["readable"]
    assert report.row_count is None
    assert tmp_store.read_bytes("quarantine", batch_key(MONTH)) == b"this is not parquet"


def test_missing_raw_file_raises(tmp_store: DataStore, small_contract: DataContract) -> None:
    with pytest.raises(FileNotFoundError, match="2024-03"):
        validate_month(MONTH, tmp_store, small_contract)
    assert read_report(MONTH, tmp_store) is None


def test_default_contract_is_loaded(
    tmp_store: DataStore, put_raw: Callable[..., str], contract: DataContract
) -> None:
    put_raw(tmp_store, MONTH, make_raw_batch(MONTH, n=5000, seed=37))
    report = validate_month(MONTH, tmp_store)
    assert report.contract_version == contract.contract_version
    assert report.failures == ["row_count"]
