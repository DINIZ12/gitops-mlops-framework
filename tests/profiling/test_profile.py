from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mlops_framework.cli import app
from mlops_framework.common.config import CHECK_NAMES
from mlops_framework.common.months import Month
from mlops_framework.common.schema import enforce_schema
from mlops_framework.common.stats import compute_batch_stats
from mlops_framework.common.storage import DataStore, raw_key
from mlops_framework.profiling.profile import (
    RETAINED_NAMES,
    aggregate,
    build_profile,
    month_stats,
    to_markdown,
    write_profile,
)
from synth import expected_count, make_raw_batch, write_raw_parquet


def put_month(store: DataStore, tmp_path: Path, month: str, n: int, seed: int, era="2023", **kw):
    frame = make_raw_batch(month, n=n, seed=seed, era=era, **kw)
    path = write_raw_parquet(frame, tmp_path / "src" / f"{month}.parquet", era)
    store.put_file(path, "raw", raw_key(month))
    return frame


def stats_of(frame, month, contract):
    return compute_batch_stats(enforce_schema(frame).frame, month, contract)


def test_month_stats_reads_raw_file(tmp_store, tmp_path: Path, contract) -> None:
    put_month(tmp_store, tmp_path, "2024-01", 2000, 1, zero_distance_share=0.05)
    stats = month_stats(tmp_store, "2024-01", contract)
    assert stats.month == "2024-01"
    assert stats.row_count == 2000
    assert stats.zero_distance.count == expected_count(0.05, 2000)
    assert stats.joint_missing.count == expected_count(0.07, 2000)


def test_aggregate_maths(contract) -> None:
    a = stats_of(
        make_raw_batch("2024-01", n=1000, seed=1, zero_distance_share=0.02), "2024-01", contract
    )
    b = stats_of(
        make_raw_batch("2024-02", n=3000, seed=2, zero_distance_share=0.10), "2024-02", contract
    )
    profile = aggregate([b, a])  # order of the input does not matter

    assert profile.months == ["2024-01", "2024-02"]
    assert profile.row_count == 4000
    assert (profile.rows_min, profile.rows_max) == (1000, 3000)
    assert list(profile.checks) == [*CHECK_NAMES, *RETAINED_NAMES]
    zero = profile.checks["zero_distance"]
    assert zero.count == expected_count(0.02, 1000) + expected_count(0.10, 3000) == 20 + 300
    assert zero.share == pytest.approx(320 / 4000)
    assert zero.min_monthly_share == pytest.approx(0.02)
    assert zero.max_monthly_share == pytest.approx(0.10)
    for name in profile.checks:
        summary = profile.checks[name]
        assert summary.count == getattr(a, name).count + getattr(b, name).count
        assert summary.min_monthly_share <= summary.share <= summary.max_monthly_share
    assert [s.month for s in profile.per_month] == ["2024-01", "2024-02"]
    assert profile.partial_columns == {}


def test_partial_columns_across_eras(contract) -> None:
    old = stats_of(make_raw_batch("2024-12", n=500, era="2023"), "2024-12", contract)
    new = stats_of(make_raw_batch("2025-07", n=500, era="2025"), "2025-07", contract)
    newest = stats_of(make_raw_batch("2026-08", n=500, era="2026"), "2026-08", contract)
    profile = aggregate([old, new, newest])
    assert profile.partial_columns == {
        "cbd_congestion_fee": ["2025-07", "2026-08"],
        "request_source": ["2026-08"],
    }


def test_aggregate_rejects_empty_and_mixed_contracts(contract) -> None:
    with pytest.raises(ValueError, match="empty"):
        aggregate([])
    a = stats_of(make_raw_batch("2024-01", n=200), "2024-01", contract)
    b = a.model_copy(update={"contract_version": "9.9.9", "month": "2024-02"})
    with pytest.raises(ValueError, match="different contracts"):
        aggregate([a, b])


def test_markdown_and_files(tmp_store, tmp_path: Path, contract) -> None:
    put_month(tmp_store, tmp_path, "2024-01", 1000, 1)
    put_month(tmp_store, tmp_path, "2024-02", 1500, 2)
    profile = build_profile(tmp_store, [Month(2024, 1), Month(2024, 2)], contract)
    md = to_markdown(profile, contract)
    assert "# Data-quality profile 2024-01 .. 2024-02" in md
    assert "rows: 2,500 (1,000-1,500 per month)" in md
    zero = profile.checks["zero_distance"]
    assert f"| Zero trip distance | {zero.count:,} |" in md
    assert "warn > 10.00%; fail > 20.00%" in md
    assert "| Retained after the duration and distance rules |" in md

    json_path, md_path = write_profile(profile, tmp_path / "out", contract)
    assert json_path.name == "profile_2024-01_2024-02.json"
    assert md_path.read_text(encoding="utf-8") == md
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["row_count"] == 2500
    assert data["checks"]["zero_distance"]["count"] == zero.count
    assert len(data["per_month"]) == 2


def test_profiling_cli(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "store"
    monkeypatch.setenv("MLOPS_STORAGE_ROOT", str(root))
    store = DataStore.local(root)
    put_month(store, tmp_path, "2024-01", 800, 1)
    out = tmp_path / "reports"
    result = CliRunner().invoke(
        app, ["profiling", "run", "--from", "2024-01", "--to", "2024-01", "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert "1 month(s), 800 rows" in result.stdout
    assert (out / "profile_2024-01_2024-01.md").is_file()
