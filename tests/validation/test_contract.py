"""The Pandera contract schema on canonical frames."""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa

from mlops_framework.common.config import DataContract
from mlops_framework.common.schema import enforce_schema
from mlops_framework.validation import COLUMN_DOMAINS, build_contract_schema, run_contract_schema
from synth import make_raw_batch


def _canonical(era: str = "2023", **kwargs: object) -> pd.DataFrame:
    return enforce_schema(make_raw_batch("2024-03", n=3000, seed=21, era=era, **kwargs)).frame


def test_schema_covers_every_contract_column(contract: DataContract) -> None:
    schema = build_contract_schema(contract)
    assert isinstance(schema, pa.DataFrameSchema)
    assert list(schema.columns) == contract.columns.known
    for name in contract.columns.required:
        assert schema.columns[name].required is True
    for name in contract.columns.optional:
        assert schema.columns[name].required is False
    assert schema.strict is False
    assert contract.contract_version in str(schema.name)


def test_domain_columns_exist_in_contract(contract: DataContract) -> None:
    assert set(COLUMN_DOMAINS) <= set(contract.columns.known)


def test_clean_canonical_frames_satisfy_the_schema(contract: DataContract) -> None:
    for era in ("2023", "2025", "2026"):
        result = run_contract_schema(_canonical(era), contract)
        assert result.schema_failures == []
        assert all(r.count == 0 for r in result.rules), [r for r in result.rules if r.count]


def test_row_level_failures_are_counted_lazily(contract: DataContract) -> None:
    frame = _canonical()
    frame.loc[frame.index[:4], "VendorID"] = pd.NA
    frame.loc[frame.index[10:16], "trip_type"] = 3
    frame.loc[frame.index[20:22], "store_and_fwd_flag"] = "X"
    frame.loc[frame.index[30:39], "passenger_count"] = 12
    frame.loc[frame.index[40:41], "DOLocationID"] = 0

    counts = {r.name: r.count for r in run_contract_schema(frame, contract).rules if r.count}
    assert counts == {
        "domain.VendorID.not_null": 4,
        "domain.trip_type.allowed_codes": 6,
        "domain.store_and_fwd_flag.allowed_codes": 2,
        "domain.passenger_count.range": 9,
        "domain.DOLocationID.range": 1,
    }


def test_nulls_in_nullable_code_columns_are_not_violations(contract: DataContract) -> None:
    result = run_contract_schema(_canonical(null_share=0.4), contract)
    assert all(r.count == 0 for r in result.rules)


def test_schema_level_failures_are_reported_apart(contract: DataContract) -> None:
    frame = _canonical().drop(columns=["tip_amount"])
    frame["trip_distance"] = frame["trip_distance"].astype("float32")
    failures = run_contract_schema(frame, contract).schema_failures
    checks = {(f.column, f.check) for f in failures}
    assert (None, "column_in_dataframe") in checks or any(
        f.detail == "tip_amount" for f in failures
    )
    assert any(f.column == "trip_distance" and "float64" in f.check for f in failures)


def test_optional_columns_are_checked_when_present(contract: DataContract) -> None:
    frame = _canonical(era="2026")
    frame["request_source"] = 1.0
    failures = run_contract_schema(frame, contract).schema_failures
    assert [f.column for f in failures] == ["request_source"]
