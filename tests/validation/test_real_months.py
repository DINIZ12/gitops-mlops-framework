"""Validation of all 44 real months 2023-01 .. 2026-08 from a local TLC mirror."""

from __future__ import annotations

from pathlib import Path

import pytest

from mlops_framework.common.config import DataContract
from mlops_framework.common.months import Month, month_range
from mlops_framework.common.storage import DataStore, raw_key
from mlops_framework.validation import batch_key, validate_month

pytestmark = pytest.mark.integration


def test_all_real_months_pass_or_warn_as_expected(
    tlc_mirror: Path, tmp_store: DataStore, contract: DataContract
) -> None:
    reports = {}
    for month in month_range("2023-01", "2026-08"):
        source = tlc_mirror / "trip-data" / f"green_tripdata_{month}.parquet"
        tmp_store.put_file(source, "raw", raw_key(month))
        reports[month] = validate_month(month, tmp_store, contract)

    assert [str(m) for m, r in reports.items() if r.status == "fail"] == []
    assert tmp_store.list_keys("quarantine") == []
    for month, report in reports.items():
        assert tmp_store.exists("validated", batch_key(month))
        # No real value violates a domain rule.
        assert not [w for w in report.warnings if w.startswith("domain.")], (month, report.warnings)
        expected_new = []
        if month >= Month.parse("2025-01"):
            expected_new.append("cbd_congestion_fee")
        if month >= Month.parse("2026-06"):
            expected_new.append("request_source")
        assert report.check("new_optional_columns").columns == expected_new, month
        joint = report.check("joint_missing").share
        assert (report.check("joint_missing").status == "warn") == (joint > 0.10)
        assert joint < 0.25
        assert report.status == ("warn" if report.warnings else "pass")

    joint_warn = [str(m) for m, r in reports.items() if "joint_missing" in r.warnings]
    assert joint_warn == [str(m) for m in month_range("2025-07", "2026-08")]
    assert reports[Month.parse("2026-08")].check("joint_missing").share == pytest.approx(
        0.155, abs=0.001
    )
