"""Contract evaluation of synthetic batches (report Section 3.1.6 acceptance tests)."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from mlops_framework.common.config import DataContract
from mlops_framework.validation import ValidationReport, evaluate_batch, worst
from synth import make_raw_batch

MONTH = "2024-03"


def _evaluate(frame: pd.DataFrame, contract: DataContract, month: str = MONTH) -> ValidationReport:
    return evaluate_batch(frame, month, contract).report


# --------------------------------------------------------------------------- must be rejected
def test_missing_required_column_is_rejected(small_contract: DataContract) -> None:
    raw = make_raw_batch(MONTH, n=5000, seed=3).drop(columns=["trip_distance"])
    report, frame = evaluate_batch(raw, MONTH, small_contract)

    assert report.status == "fail"
    assert report.failures == ["required_columns"]
    assert report.check("required_columns").columns == ["trip_distance"]
    assert report.evaluated is False
    assert frame is None
    assert [p.kind for p in report.schema_problems] == ["missing_required"]


def test_text_in_numeric_column_is_rejected(small_contract: DataContract) -> None:
    raw = make_raw_batch(MONTH, n=5000, seed=3)
    fare = raw["fare_amount"].astype("str")
    raw["fare_amount"] = fare.where(np.arange(len(raw)) % 10 != 0, "n/a")
    report = _evaluate(raw, small_contract)

    assert report.status == "fail"
    assert report.failures == ["column_types"]
    check = report.check("column_types")
    assert check.columns == ["fare_amount"]
    assert "non-numeric" in check.detail


def test_non_integral_code_is_rejected(small_contract: DataContract) -> None:
    raw = make_raw_batch(MONTH, n=5000, seed=3)
    raw.loc[raw.index[:5], "RatecodeID"] = 1.5
    report = _evaluate(raw, small_contract)
    assert report.status == "fail"
    assert report.check("column_types").columns == ["RatecodeID"]


def test_unparseable_timestamps_are_rejected(small_contract: DataContract) -> None:
    raw = make_raw_batch(MONTH, n=5000, seed=3)
    raw["lpep_pickup_datetime"] = pd.Series(["yesterday"] * len(raw), dtype="str")
    report = _evaluate(raw, small_contract)
    assert report.status == "fail"
    assert report.check("column_types").columns == ["lpep_pickup_datetime"]


def test_thirty_percent_core_nulls_are_rejected(small_contract: DataContract) -> None:
    report = _evaluate(make_raw_batch(MONTH, n=5000, seed=4, null_share=0.30), small_contract)

    assert report.status == "fail"
    joint = report.check("joint_missing")
    assert joint.status == "fail"
    assert joint.share == pytest.approx(0.30)
    assert "passenger_count 30.00%" in joint.detail
    for column in ("passenger_count", "RatecodeID", "payment_type", "store_and_fwd_flag"):
        assert report.null_counts[column].share == pytest.approx(0.30)


def _with_missing(raw: pd.DataFrame, column: str, count: int) -> pd.DataFrame:
    """``raw`` with ``column`` missing in its first ``count`` rows (ids become nullable)."""
    out = raw.copy()
    values = out[column].astype("Float64" if column == "trip_distance" else "Int64")
    values.iloc[:count] = pd.NA
    out[column] = values
    return out


CORE_FIELD_CHECK = "negative_distance_or_null_timestamp"


@pytest.mark.parametrize(
    ("column", "share"),
    [("trip_distance", 0.30), ("trip_distance", 1.0), ("PULocationID", 0.002),
     ("DOLocationID", 0.002)],
    ids=["distance-30pct", "distance-all", "pu-zone-0.2pct", "do-zone-0.2pct"],
)  # fmt: skip
def test_missing_core_fields_are_rejected(
    small_contract: DataContract, column: str, share: float
) -> None:
    n = 5000
    raw = _with_missing(make_raw_batch(MONTH, n=n, seed=6), column, round(share * n))
    report, frame = evaluate_batch(raw, MONTH, small_contract)

    assert report.status == "fail"
    assert CORE_FIELD_CHECK in report.failures
    check = report.check(CORE_FIELD_CHECK)
    assert check.count == round(share * n)
    assert check.share == pytest.approx(share)
    assert report.null_counts[column].count == round(share * n)
    assert frame is None


def test_missing_distance_below_the_limit_is_not_rejected(small_contract: DataContract) -> None:
    n = 10_000
    limit = small_contract.checks[CORE_FIELD_CHECK].fail
    count = round(limit * n)  # exactly at the limit: still passes
    raw = _with_missing(make_raw_batch(MONTH, n=n, seed=6), "trip_distance", count)
    check = _evaluate(raw, small_contract).check(CORE_FIELD_CHECK)
    assert check.count == count
    assert check.status == "pass"


def test_five_percent_non_positive_durations_are_rejected(small_contract: DataContract) -> None:
    raw = make_raw_batch(MONTH, n=5000, seed=5, non_positive_share=0.05)
    report = _evaluate(raw, small_contract)

    assert report.status == "fail"
    assert "non_positive_duration" in report.failures
    assert report.check("non_positive_duration").share == pytest.approx(0.05)


def test_too_few_rows_fail(contract: DataContract) -> None:
    report = _evaluate(make_raw_batch(MONTH, n=5000, seed=3), contract)
    assert report.status == "fail"
    assert report.failures == ["row_count"]
    # The other checks are still evaluated.
    assert report.evaluated is True


def test_all_structural_problems_are_reported_together(small_contract: DataContract) -> None:
    raw = make_raw_batch(MONTH, n=5000, seed=3).drop(columns=["trip_type", "VendorID"])
    raw["trip_distance"] = raw["trip_distance"].astype("str")
    report = _evaluate(raw, small_contract)
    assert set(report.failures) == {"required_columns", "column_types"}
    assert report.check("required_columns").columns == ["VendorID", "trip_type"]
    assert report.check("required_columns").count == 2


# --------------------------------------------------------------------------- must pass
def test_clean_2023_batch_passes(small_contract: DataContract) -> None:
    report, frame = evaluate_batch(make_raw_batch(MONTH, n=5000, seed=6), MONTH, small_contract)

    assert report.status == "pass", report.failures + report.warnings
    assert report.evaluated is True
    assert frame is not None
    assert len(frame) == 5000  # all rows kept: record filtering is the feature library's job
    # ehail_fee is optional but not new: no warning.
    assert report.check("new_optional_columns").status == "pass"
    assert report.retained_after_duration_distance is not None
    assert 0.8 < report.retained_after_duration_distance.share < 1.0


def test_full_size_batch_passes_real_contract(contract: DataContract) -> None:
    report = _evaluate(make_raw_batch(MONTH, n=20_000, seed=7), contract)
    assert report.status == "pass"
    assert report.check("row_count").status == "pass"


def test_2026_batch_with_15_percent_joint_nulls_passes_with_warning(
    small_contract: DataContract, raw_batch_2026: pd.DataFrame
) -> None:
    report, frame = evaluate_batch(raw_batch_2026, "2026-08", small_contract)

    assert report.status == "warn"
    assert frame is not None
    assert report.failures == []
    joint = report.check("joint_missing")
    assert joint.status == "warn"
    assert joint.share == pytest.approx(0.15)
    new = report.check("new_optional_columns")
    assert new.status == "warn"
    assert new.columns == ["cbd_congestion_fee", "request_source"]
    assert "cbd_congestion_fee" in new.detail
    assert "request_source" in new.detail


def test_2025_batch_warns_on_cbd_fee_only(small_contract: DataContract) -> None:
    report = _evaluate(
        make_raw_batch("2025-07", n=5000, seed=8, era="2025"), small_contract, "2025-07"
    )
    assert report.status == "warn"
    assert report.warnings == ["new_optional_columns"]
    assert report.check("new_optional_columns").columns == ["cbd_congestion_fee"]


def test_unknown_column_warns_and_names_it(small_contract: DataContract) -> None:
    raw = make_raw_batch(MONTH, n=5000, seed=9)
    raw["airport_fee"] = 1.75
    report, frame = evaluate_batch(raw, MONTH, small_contract)

    assert report.status == "warn"
    assert report.warnings == ["unknown_columns"]
    check = report.check("unknown_columns")
    assert check.columns == ["airport_fee"]
    assert "airport_fee" in check.detail
    assert frame is not None
    assert "airport_fee" in frame.columns


def test_unknown_code_warns_via_contract_schema(small_contract: DataContract) -> None:
    raw = make_raw_batch(MONTH, n=5000, seed=10)
    raw.loc[raw.index[:7], "VendorID"] = 9
    raw.loc[raw.index[10:13], "PULocationID"] = 300
    report = _evaluate(raw, small_contract)

    assert report.status == "warn"
    assert set(report.warnings) == {"domain.VendorID.allowed_codes", "domain.PULocationID.range"}
    vendor = report.check("domain.VendorID.allowed_codes")
    assert vendor.count == 7
    assert vendor.share == pytest.approx(7 / 5000)
    assert report.check("domain.PULocationID.range").count == 3


def test_overall_status_is_worst() -> None:
    assert worst([]) == "pass"
    assert worst(["pass", "warn", "pass"]) == "warn"
    assert worst(["warn", "fail", "pass"]) == "fail"


def test_report_json_round_trip(small_contract: DataContract, raw_batch_2026: pd.DataFrame) -> None:
    now = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
    report = evaluate_batch(
        raw_batch_2026, "2026-08", small_contract, source_key="k", source_sha256="abc", now=now
    ).report
    text = report.model_dump_json()
    again = ValidationReport.model_validate_json(text)

    assert again == report
    assert again.validated_at == now
    assert again.contract_version == small_contract.contract_version == "1.1.0"
    assert again.source_sha256 == "abc"
    assert again.warnings == report.warnings


def test_every_contract_check_is_in_the_report(small_contract: DataContract) -> None:
    report = _evaluate(make_raw_batch(MONTH, n=5000, seed=11), small_contract)
    names = [c.name for c in report.checks]
    for name, tolerance in small_contract.checks.items():
        check = report.check(name)
        assert check.kind == "share"
        assert (check.warn, check.fail) == (tolerance.warn, tolerance.fail)
    assert names[:5] == [
        "row_count",
        "required_columns",
        "column_types",
        "new_optional_columns",
        "unknown_columns",
    ]


# --------------------------------------------------------------------------- boundaries
N_BOUNDARY = 10_000
_QUIET = {"non_positive_share": 0.0}

# (check, synth keyword, limit, level above the limit, extra synth keywords)
BOUNDARIES = [
    ("joint_missing", "null_share", 0.10, "warn", {}),
    ("joint_missing", "null_share", 0.25, "fail", {}),
    ("trip_type_missing", "trip_type_extra_null_share", 0.10, "warn", {"null_share": 0.0}),
    ("trip_type_missing", "trip_type_extra_null_share", 0.25, "fail", {"null_share": 0.0}),
    ("outside_month", "outside_month_share", 0.01, "fail", {}),
    ("non_positive_duration", "non_positive_share", 0.01, "fail", {}),
    ("duration_under_1min", "short_share", 0.05, "warn", _QUIET),
    ("duration_under_1min", "short_share", 0.10, "fail", _QUIET),
    ("duration_over_60min", "long_share", 0.03, "warn", {}),
    ("duration_over_60min", "long_share", 0.10, "fail", {}),
    ("zero_distance", "zero_distance_share", 0.10, "warn", {}),
    ("zero_distance", "zero_distance_share", 0.20, "fail", {}),
    ("distance_over_100", "far_distance_share", 0.01, "fail", {}),
    ("negative_distance_or_null_timestamp", "negative_distance_share", 0.001, "fail", {}),
    ("negative_distance_or_null_timestamp", "null_timestamp_share", 0.001, "fail", {}),
    ("negative_fare", "negative_fare_share", 0.02, "warn", {}),
    ("passenger_count_zero", "passenger_zero_share", 0.05, "warn", {}),
    ("passenger_count_7_9", "passenger_high_share", 0.01, "warn", {}),
    ("unknown_zone", "unknown_zone_share", 0.05, "warn", {}),
    ("duplicates", "duplicate_share", 0.01, "fail", {}),
]


@pytest.mark.parametrize(
    ("check", "keyword", "limit", "level", "extra"),
    BOUNDARIES,
    ids=[f"{b[0]}-{b[3]}-{b[2]}" for b in BOUNDARIES],
)
def test_boundary_exactly_at_limit_and_one_row_above(
    small_contract: DataContract,
    check: str,
    keyword: str,
    limit: float,
    level: str,
    extra: dict[str, float],
) -> None:
    tolerance = small_contract.checks[check]
    assert limit == getattr(tolerance, level)
    below_level = "warn" if level == "fail" and tolerance.warn is not None else "pass"
    at_count = round(limit * N_BOUNDARY)

    for count, expected in ((at_count, below_level), (at_count + 1, level)):
        raw = make_raw_batch(MONTH, n=N_BOUNDARY, seed=12, **{**extra, keyword: count / N_BOUNDARY})
        report = _evaluate(raw, small_contract)
        result = report.check(check)
        assert result.count == count
        assert result.status == expected, (count, result)
        assert report.status == worst([below_level, expected])


def test_row_count_boundary(contract: DataContract) -> None:
    raw = make_raw_batch(MONTH, n=contract.min_rows, seed=13)
    assert _evaluate(raw, contract).check("row_count").status == "pass"
    assert _evaluate(raw.iloc[1:], contract).check("row_count").status == "fail"
